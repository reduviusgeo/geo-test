import logging
import os
import re
import time
from typing import Callable
import numpy as np
import ollama
import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoProcessor

from database import DB_PATH, carregar_todas_metas, salvar_meta
from geolocalizador import GeolocalizadorStreetCLIP
from modelos import Meta, MetaRanqueada, PrevisaoPais, ResultadoAnalise
from paises import normalizar_nome_pais, slug_pais
from validacao import META_PADRAO_TAMANHO, validar_imagem_meta
from visao_utils import (
    extrair_tensor,
    gerar_recortes_siglip,
    normalizar_vetor,
    preparar_imagem_ollama,
    salvar_npz_atomico,
    selecionar_dispositivo,
    zscore,
)

logger = logging.getLogger(__name__)

INDICE_PATH = "indice_siglip.npz"
MODELO_SIGLIP_PADRAO = "google/siglip-base-patch16-384"

PESO_SIGLIP_TEXTO = 0.80
PESO_SIGLIP_IMAGEM = 0.20
VLM_CONFIANCA_MINIMA = 50
SIGLIP_SCORE_MINIMO = 0.0


def detectar_modelo_ollama() -> str | None:
    """Detecta um modelo multimodal instalado no Ollama local por ordem de preferência.

    Returns:
        Nome do modelo encontrado ou None caso o servidor Ollama não responda ou
        não possua modelos instalados.
    """
    try:
        lista = ollama.list()
        modelos = lista.get("models", []) if isinstance(lista, dict) else getattr(lista, "models", [])
        nomes = []
        for m in modelos:
            nome = m.get("model") or m.get("name") if isinstance(m, dict) else getattr(m, "model", "")
            if nome:
                nomes.append(nome)
        preferencia = ["qwen3-vl:2b-instruct", "qwen2.5vl:3b", "gemma3:4b", "qwen3-vl:2b", "moondream"]
        for pref in preferencia:
            for n in nomes:
                if n == pref or n.startswith(pref):
                    return n
        return nomes[0] if nomes else None
    except (OSError, ConnectionError, RuntimeError, ValueError) as exc:
        logger.warning("Não foi possível consultar modelos do Ollama: %s", exc)
        return None


class MotorGeoMeta:
    """Pipeline híbrido para geolocalização e recuperação de metas visuais do GeoGuessr.

    Combina StreetCLIP para prever probabilidades entre os 139 territórios, SigLIP
    multi-recorte restrito aos países previstos e verificação visual opcional via VLM local.

    Attributes:
        db_path: Caminho do banco SQLite contendo as metas.
        indice_path: Caminho do arquivo `.npz` com embeddings pré-computados do SigLIP.
        modelo_siglip: Identificador Hugging Face do modelo SigLIP utilizado.
        geolocalizador: Instância de `GeolocalizadorStreetCLIP`.
        device: Dispositivo de inferência (`cuda` ou `cpu`).
        dtype: Precisão numérica utilizada na inferência SigLIP.
    """

    def __init__(self, db_path: str = DB_PATH, indice_path: str = INDICE_PATH) -> None:
        """Inicializa o motor híbrido sem carregar pesos na memória até o primeiro uso.

        Args:
            db_path: Caminho do banco SQLite de metas.
            indice_path: Caminho do índice vetorial `.npz` das metas.
        """
        self.db_path = db_path
        self.indice_path = indice_path
        self.modelo_siglip = MODELO_SIGLIP_PADRAO
        self.geolocalizador = GeolocalizadorStreetCLIP()
        self.processor = None
        self.model = None
        # Em GPUs de 4 GB (ex.: GTX 1650), mantém SigLIP na CPU para preservar VRAM para o Ensemble
        dev = selecionar_dispositivo()
        if dev.type == "cuda" and torch.cuda.get_device_properties(0).total_memory < 5 * (1024**3):
            self.device = torch.device("cpu")
        else:
            self.device = dev
        self.dtype: torch.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.ids: np.ndarray | None = None
        self.emb_texto: np.ndarray | None = None
        self.emb_imagem: np.ndarray | None = None
        self.tem_imagem: np.ndarray | None = None
        self.metas: list[Meta] = []
        self._carregado = False

    def esta_carregado(self) -> bool:
        """Indica se StreetCLIP, banco local, índice e SigLIP já foram carregados.

        Returns:
            True após a conclusão de `carregar`.
        """
        return self._carregado

    def carregar(self, callback_status: Callable[[str], None] | None = None) -> None:
        """Carrega o geolocalizador, o índice local de metas e o modelo SigLIP.

        Args:
            callback_status: Função opcional para reportar etapas do carregamento.
        """
        if self._carregado:
            return

        self.geolocalizador.carregar(callback_status=callback_status)

        if callback_status:
            callback_status("Carregando índice local de metas...")

        por_id = carregar_todas_metas(self.db_path)

        if os.path.exists(self.indice_path):
            with np.load(self.indice_path, allow_pickle=False) as dados:
                self.modelo_siglip = str(dados["modelo"])
                ids_brutos = dados["ids"]
                emb_txt_bruto = dados["emb_texto"]
                emb_img_bruto = dados["emb_imagem"]
                tem_img_bruto = dados["tem_imagem"]

            indices_validos = [i for i, mid in enumerate(ids_brutos) if int(mid) in por_id]
            self.ids = ids_brutos[indices_validos].astype(np.int32)
            self.emb_texto = emb_txt_bruto[indices_validos].astype(np.float32)
            self.emb_imagem = emb_img_bruto[indices_validos].astype(np.float32)
            self.tem_imagem = tem_img_bruto[indices_validos].astype(bool)
            self.metas = [por_id[int(mid)] for mid in self.ids]
        else:
            self.ids = np.array([], dtype=np.int32)
            self.emb_texto = np.zeros((0, 768), dtype=np.float32)
            self.emb_imagem = np.zeros((0, 768), dtype=np.float32)
            self.tem_imagem = np.array([], dtype=bool)
            self.metas = []

        if callback_status:
            callback_status(f"Carregando modelo SigLIP ({self.device.type.upper()})...")

        self.processor = AutoProcessor.from_pretrained(self.modelo_siglip)
        self.model = AutoModel.from_pretrained(self.modelo_siglip)
        self.model.to(device=self.device, dtype=self.dtype)
        self.model.eval()
        self._carregado = True

    def _mover_inputs(self, inputs: dict) -> dict[str, torch.Tensor]:
        """Move tensores de entrada do SigLIP para o dispositivo e dtype configurados.

        Args:
            inputs: Dicionário de tensores produzido pelo `AutoProcessor`.

        Returns:
            Dicionário com tensores alocados no dispositivo do modelo.
        """
        return {
            chave: (
                valor.to(device=self.device, dtype=self.dtype)
                if valor.is_floating_point()
                else valor.to(device=self.device)
            )
            for chave, valor in inputs.items()
        }

    def _codificar_texto(self, texto: str) -> np.ndarray:
        """Gera embedding L2-normalizado de um texto descritivo via SigLIP.

        Args:
            texto: Descrição textual da meta.

        Returns:
            Vetor `float32` normalizado.
        """
        assert self.processor is not None and self.model is not None
        inputs = self.processor(
            text=[texto],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        inputs_dev = self._mover_inputs(inputs)
        with torch.inference_mode():
            feat = extrair_tensor(self.model.get_text_features(**inputs_dev))
        return normalizar_vetor(feat.float().cpu().numpy().astype(np.float32))[0]

    def _codificar_imagens(self, imagens: list[Image.Image]) -> np.ndarray:
        """Gera embeddings L2-normalizados para um lote de imagens via SigLIP.

        Args:
            imagens: Lista de imagens PIL a codificar.

        Returns:
            Matriz `float32` onde cada linha corresponde a uma imagem normalizada.
        """
        assert self.processor is not None and self.model is not None
        inputs = self.processor(images=imagens, return_tensors="pt")
        inputs_dev = self._mover_inputs(inputs)
        with torch.inference_mode():
            feat = extrair_tensor(self.model.get_image_features(**inputs_dev))
        return normalizar_vetor(feat.float().cpu().numpy().astype(np.float32))

    def analisar_imagem(
        self,
        caminho_imagem: str,
        top_k: int = 12,
        usar_vlm: bool = False,
        usar_multiview: bool = True,
        remover_hud: bool = True,
        priorizar_microestados: bool = False,
        callback_status: Callable[[str], None] | None = None,
    ) -> ResultadoAnalise:
        """Executa o pipeline completo de identificação de país e busca de metas.

        Mantém operação 100% offline por padrão (`usar_vlm=False`), utilizando o
        StreetCLIP multi-view para restringir os países candidatos antes da busca
        semântica e visual no índice local do SigLIP.

        Args:
            caminho_imagem: Caminho da imagem/captura a analisar.
            top_k: Quantidade máxima de metas candidatas selecionadas pelo SigLIP.
            usar_vlm: Se True, aciona um VLM local via Ollama para filtrar falsos positivos.
            usar_multiview: Ativa agregação multi-view no StreetCLIP.
            remover_hud: Ativa aparo suave de HUD em capturas widescreen no StreetCLIP.
            callback_status: Função opcional para atualizar progresso durante a execução.

        Returns:
            Instância de `ResultadoAnalise` com países previstos, metas e métricas.
        """
        if not self._carregado:
            self.carregar(callback_status=callback_status)

        t0 = time.time()
        with Image.open(caminho_imagem) as arquivo_img:
            img = arquivo_img.convert("RGB")

        if callback_status:
            callback_status("Identificando país e subdivisão (StreetCLIP + OSV-5M + GeoCLIP)...")

        paises_streetclip, subdivisoes = self.geolocalizador.prever_localizacao(
            img,
            top_n=5,
            top_n_subdivisoes=4,
            usar_multiview=usar_multiview,
            remover_hud=remover_hud,
            priorizar_microestados=priorizar_microestados,
        )

        paises_alvo = self._selecionar_paises_alvo(paises_streetclip)
        conjunto_alvos = set(paises_alvo)

        indices_permitidos = [
            i
            for i, m in enumerate(self.metas)
            if normalizar_nome_pais(m.pais) in conjunto_alvos
        ]

        if not indices_permitidos:
            paises_txt = ", ".join(f"{p.pais} ({p.confianca_pct:.1f}%)" for p in paises_streetclip[:3])
            aviso = (
                f"StreetCLIP identificou: {paises_txt}.\n\n"
                "Ainda não há metas cadastrados no banco local para esse(s) país(es). "
                "Você pode cadastrá-los manualmente ou executar o scraper para esses países."
            )
            return ResultadoAnalise(
                paises=paises_streetclip,
                subdivisoes=subdivisoes,
                paises_alvo_metas=paises_alvo,
                sem_metas_no_banco=True,
                analise_vlm=aviso,
                tempo_s=round(time.time() - t0, 1),
            )

        if callback_status:
            nomes_str = ", ".join(paises_alvo)
            callback_status(f"Buscando metas de {nomes_str} (SigLIP)...")

        candidatas = self._ranquear_metas_siglip(
            img=img,
            indices_permitidos=indices_permitidos,
            paises_streetclip=paises_streetclip,
            top_k=top_k,
        )

        analise_vlm = ""
        modelo_vlm_usado = None
        vlm_filtrou = False
        metas_finais = candidatas
        metas_descartadas: list[MetaRanqueada] = []

        if usar_vlm and candidatas:
            modelo_vlm_usado = detectar_modelo_ollama()
            if modelo_vlm_usado:
                if callback_status:
                    callback_status(f"Verificando metas na cena com {modelo_vlm_usado}...")
                try:
                    img_bytes = preparar_imagem_ollama(img, max_lado=640)
                    qtd_vlm = min(len(candidatas), 6 if "instruct" in modelo_vlm_usado.lower() else 5)
                    veredito = self._filtrar_com_vlm(modelo_vlm_usado, img_bytes, candidatas[:qtd_vlm])

                    if veredito is not None:
                        vlm_filtrou = True
                        metas_finais = veredito["confirmadas"]
                        metas_descartadas = veredito["descartadas"]
                        analise_vlm = veredito["resumo_texto"]
                    else:
                        analise_vlm = "(O VLM não retornou resposta estruturada; exibindo metas do SigLIP.)"
                except (OSError, ConnectionError, RuntimeError, ValueError) as exc:
                    logger.warning("Falha ao consultar VLM no Ollama: %s", exc)
                    analise_vlm = "(Ollama indisponível no momento; exibindo metas do SigLIP.)"
            else:
                analise_vlm = "(Nenhum modelo de visão encontrado no Ollama; exibindo metas do SigLIP.)"

        return ResultadoAnalise(
            paises=paises_streetclip,
            subdivisoes=subdivisoes,
            paises_alvo_metas=paises_alvo,
            metas=metas_finais,
            metas_descartadas=metas_descartadas,
            vlm_filtrou=vlm_filtrou,
            sem_metas_no_banco=False,
            analise_vlm=analise_vlm,
            modelo_vlm=modelo_vlm_usado,
            tempo_s=round(time.time() - t0, 1),
        )

    @staticmethod
    def _selecionar_paises_alvo(paises_streetclip: list[PrevisaoPais]) -> list[str]:
        """Seleciona o país líder e eventuais secundários relevantes para filtrar metas.

        Args:
            paises_streetclip: Previsões ordenadas do StreetCLIP.

        Returns:
            Lista contendo o Top 1 e até dois países adicionais com confiança >= 5.0%.
        """
        if not paises_streetclip:
            return []
        alvos = [paises_streetclip[0].pais]
        for prev in paises_streetclip[1:3]:
            if prev.confianca_pct >= 5.0:
                alvos.append(prev.pais)
        return alvos

    def _ranquear_metas_siglip(
        self,
        img: Image.Image,
        indices_permitidos: list[int],
        paises_streetclip: list[PrevisaoPais],
        top_k: int,
    ) -> list[MetaRanqueada]:
        """Ranqueia metas dos países filtrados combinando similaridade texto e imagem.

        Args:
            img: Imagem PIL da cena.
            indices_permitidos: Índices no cache pertencentes aos países-alvo.
            paises_streetclip: Previsões do StreetCLIP usadas para bônus ponderado.
            top_k: Limite máximo de metas candidatas retornadas.

        Returns:
            Lista ordenada de `MetaRanqueada`.
        """
        assert self.emb_texto is not None and self.emb_imagem is not None and self.tem_imagem is not None

        recortes = gerar_recortes_siglip(img)
        vecs_img = self._codificar_imagens(recortes)

        idx_arr = np.array(indices_permitidos, dtype=np.int32)
        sub_emb_txt = self.emb_texto[idx_arr]
        sub_emb_img = self.emb_imagem[idx_arr]
        sub_tem_img = self.tem_imagem[idx_arr]

        sims_img_txt = vecs_img @ sub_emb_txt.T
        bruto_img_txt = 0.35 * sims_img_txt[0] + 0.65 * np.max(sims_img_txt[1:], axis=0)
        z_img_txt = zscore(bruto_img_txt)

        sims_img_img = vecs_img @ sub_emb_img.T
        bruto_img_img = 0.35 * sims_img_img[0] + 0.65 * np.max(sims_img_img[1:], axis=0)
        z_img_img = zscore(bruto_img_img, mascara=sub_tem_img)

        score_sub = PESO_SIGLIP_TEXTO * z_img_txt + PESO_SIGLIP_IMAGEM * z_img_img

        mapa_prob = {p.pais: p.confianca_pct for p in paises_streetclip}
        bonus_pais = np.array(
            [mapa_prob.get(normalizar_nome_pais(self.metas[int(i)].pais), 0.0) / 100.0 for i in idx_arr],
            dtype=np.float32,
        )
        score_final = score_sub + 0.35 * bonus_pais

        ordem_sub = np.argsort(score_final)[::-1]
        filtrados = [pos for pos in ordem_sub if float(score_final[int(pos)]) >= SIGLIP_SCORE_MINIMO]
        if not filtrados and len(ordem_sub) > 0:
            filtrados = [ordem_sub[0]]
        top_sub = np.array(filtrados[: min(top_k, len(filtrados))], dtype=np.int32)

        max_sc = float(score_final[top_sub[0]]) if len(top_sub) > 0 else 1.0
        min_sc = float(score_final[top_sub[-1]]) if len(top_sub) > 0 else 0.0
        span = max(max_sc - min_sc, 1e-6)

        candidatas: list[MetaRanqueada] = []
        for rank, pos in enumerate(top_sub, start=1):
            idx_global = int(idx_arr[int(pos)])
            m = self.metas[idx_global]
            sc = float(score_final[int(pos)])
            rel = 40.0 + 55.0 * ((sc - min_sc) / span)
            candidatas.append(
                MetaRanqueada(
                    id=m.id,
                    pais=m.pais,
                    pais_normalizado=normalizar_nome_pais(m.pais),
                    regiao=m.regiao,
                    categoria=m.categoria,
                    descricao=m.descricao,
                    imagem_local=m.imagem_local,
                    fonte_url=m.fonte_url,
                    titulo=m.titulo,
                    origem=m.origem,
                    rank=rank,
                    score=sc,
                    relevancia_pct=round(float(np.clip(rel, 0.1, 99.9)), 1),
                )
            )
        return candidatas

    def _filtrar_com_vlm(
        self,
        modelo: str,
        imagem_bytes: bytes,
        candidatas: list[MetaRanqueada],
    ) -> dict | None:
        """Consulta o VLM local para confirmar ou descartar visualmente as metas candidatas.

        Args:
            modelo: Nome do modelo Ollama multimodal.
            imagem_bytes: Imagem codificada em JPEG.
            candidatas: Metas ranqueadas pelo SigLIP para verificação.

        Returns:
            Dicionário com chaves `'confirmadas'`, `'descartadas'` e `'resumo_texto'`, ou
            None se a resposta do modelo não puder ser interpretada.
        """
        lista_txt = "\n".join(
            f"{i}. ({c.pais_normalizado}) {c.descricao[:150]}"
            for i, c in enumerate(candidatas, start=1)
        )

        prompt = (
            "Look carefully at the Street View image and verify each candidate clue below.\n\n"
            f"{lista_txt}\n\n"
            "Rules:\n"
            "- Write OBS: followed by 1 short sentence in Portuguese describing what actually exists in the photo.\n"
            "- Then write ONE line for EACH number from 1 to "
            f"{len(candidatas)} in this exact format:\n"
            "  N: SIM | <confidence 60-95> | <short Portuguese reason pointing where it is>\n"
            "  OR\n"
            "  N: NAO | 0 | <short Portuguese reason why it is absent>\n"
            "- Answer SIM only if the described object (pole, sign, bollard, plate) OR visual trait "
            "(soil color, vegetation, road type, roofs) is genuinely visible in the photo.\n"
            "- Answer NAO whenever a described object (like a specific pole, sign, transformer, or bollard) "
            "is NOT visible or looks clearly different."
        )

        resp = ollama.chat(
            model=modelo,
            messages=[{"role": "user", "content": prompt, "images": [imagem_bytes]}],
            options={"temperature": 0.1, "num_ctx": 2048, "num_predict": 320, "repeat_penalty": 1.12},
        )
        bruto = (resp["message"].get("content") or "").strip()
        if not bruto:
            return None

        obs, por_indice = self._interpretar_resposta_vlm(bruto)
        if not por_indice:
            return None

        confirmadas: list[MetaRanqueada] = []
        descartadas: list[MetaRanqueada] = []

        for i, cand in enumerate(candidatas, start=1):
            if i in por_indice:
                presente, conf, motivo = por_indice[i]
                ok = presente and conf >= VLM_CONFIANCA_MINIMA
            else:
                ok = False
                conf = 0.0
                motivo = "Detalhe específico não visível na imagem."

            item = MetaRanqueada(
                id=cand.id,
                pais=cand.pais,
                pais_normalizado=cand.pais_normalizado,
                regiao=cand.regiao,
                categoria=cand.categoria,
                descricao=cand.descricao,
                imagem_local=cand.imagem_local,
                fonte_url=cand.fonte_url,
                titulo=cand.titulo,
                origem=cand.origem,
                rank=cand.rank,
                score=cand.score,
                relevancia_pct=round(float(np.clip(conf, 0.1, 99.9)), 1) if ok else cand.relevancia_pct,
                vlm_confirmado=ok,
                vlm_confianca=round(conf, 1),
                vlm_motivo=motivo or ("Confirmado visualmente na imagem." if ok else "Não visível na imagem."),
            )

            if ok:
                confirmadas.append(item)
            else:
                descartadas.append(item)

        confirmadas.sort(key=lambda x: (x.vlm_confianca or 0.0, x.score), reverse=True)

        linhas_resumo = []
        if obs:
            linhas_resumo.append(f"O que a IA viu na imagem:\n{obs}")
        linhas_resumo.append(
            f"\nFiltro visual ({modelo}): {len(confirmadas)} meta(s) confirmado(s), "
            f"{len(descartadas)} descartado(s) por não aparecerem na cena."
        )

        return {
            "confirmadas": confirmadas,
            "descartadas": descartadas,
            "resumo_texto": "\n".join(linhas_resumo),
        }

    @staticmethod
    def _interpretar_resposta_vlm(bruto: str) -> tuple[str, dict[int, tuple[bool, float, str]]]:
        """Extrai observação geral e veredictos numerados da resposta textual do VLM.

        Args:
            bruto: Texto completo retornado pelo modelo Ollama.

        Returns:
            Tupla `(observacao, veredictos_por_indice)` onde cada veredicto traz
            `(presente, confianca, motivo)`.
        """
        obs = ""
        por_indice: dict[int, tuple[bool, float, str]] = {}

        for linha in bruto.splitlines():
            l = linha.strip()
            if not l:
                continue
            if l.upper().startswith("OBS:"):
                obs = l[4:].strip()
                continue

            m = re.match(
                r"^\[?(\d+)\]?\s*[\.\:\-]\s*(SIM|YES|NAO|NÃO|NO)\b(.*)$",
                l,
                flags=re.IGNORECASE,
            )
            if not m:
                continue

            idx = int(m.group(1))
            presente = m.group(2).upper() in ("SIM", "YES")
            resto = m.group(3).strip().lstrip("|:- ")

            conf = 80.0 if presente else 0.0
            motivo = ""
            if "|" in resto:
                partes = [p.strip() for p in resto.split("|", 1)]
                num_m = re.search(r"(\d+(?:\.\d+)?)", partes[0])
                if num_m:
                    conf = float(num_m.group(1))
                    motivo = partes[1] if len(partes) > 1 else ""
                else:
                    motivo = resto
            else:
                num_m = re.match(r"^(\d+(?:\.\d+)?)\s*%?\s*[\-\|:]?\s*(.*)$", resto)
                if num_m:
                    conf = float(num_m.group(1))
                    motivo = num_m.group(2).strip()
                else:
                    motivo = resto

            conf = float(np.clip(conf, 0.0, 99.9))
            por_indice[idx] = (presente, conf, motivo)

        return obs, por_indice

    def adicionar_meta_manual(
        self,
        nome: str,
        pais: str,
        categoria: str,
        descricao: str,
        caminho_imagem_origem: str,
        callback_status: Callable[[str], None] | None = None,
    ) -> Meta:
        """Valida, padroniza, salva no SQLite e indexa incrementalmente uma meta manual.

        Args:
            nome: Título curto identificador da meta.
            pais: País associado à meta.
            categoria: Categoria padronizada da pista.
            descricao: Descrição detalhada da pista visual.
            caminho_imagem_origem: Caminho da imagem de referência escolhida pelo usuário.
            callback_status: Função opcional para reportar progresso.

        Returns:
            Instância de `Meta` recém-salva e indexada.

        Raises:
            ValueError: Se a imagem de referência falhar na validação de tamanho ou formato.
        """
        if not self._carregado:
            self.carregar(callback_status=callback_status)

        ok, msg, _ = validar_imagem_meta(caminho_imagem_origem)
        if not ok:
            raise ValueError(msg)

        if callback_status:
            callback_status("Padronizando imagem e salvando meta...")

        pasta_destino = os.path.join("imagens", "manuais")
        os.makedirs(pasta_destino, exist_ok=True)
        nome_arq = f"{slug_pais(pais)}_{int(time.time() * 1000)}.png"
        caminho_local = os.path.join(pasta_destino, nome_arq)

        with Image.open(caminho_imagem_origem) as arquivo_img:
            img = arquivo_img.convert("RGB")
        img_norm = ImageOps.fit(img, META_PADRAO_TAMANHO, method=Image.Resampling.LANCZOS)
        img_norm.save(caminho_local, format="PNG")

        novo_id = salvar_meta(
            pais=pais,
            regiao=None,
            categoria=categoria,
            descricao=descricao,
            imagem_url=None,
            imagem_local=caminho_local,
            fonte_url="manual",
            titulo=nome,
            origem="manual",
            db_path=self.db_path,
        )

        if callback_status:
            callback_status("Indexando novo meta no SigLIP...")

        texto_para_indexar = f"{nome}. {descricao}" if nome else descricao
        vec_txt = self._codificar_texto(texto_para_indexar)
        vec_img = self._codificar_imagens([img_norm])[0]

        meta_obj = Meta(
            id=novo_id,
            pais=pais,
            regiao=None,
            categoria=categoria,
            descricao=descricao,
            imagem_local=caminho_local,
            fonte_url="manual",
            titulo=nome,
            origem="manual",
        )

        assert self.ids is not None
        assert self.emb_texto is not None
        assert self.emb_imagem is not None
        assert self.tem_imagem is not None

        if len(self.metas) == 0:
            self.ids = np.array([novo_id], dtype=np.int32)
            self.emb_texto = vec_txt.reshape(1, -1)
            self.emb_imagem = vec_img.reshape(1, -1)
            self.tem_imagem = np.array([True], dtype=bool)
        else:
            self.ids = np.append(self.ids, np.int32(novo_id))
            self.emb_texto = np.vstack([self.emb_texto, vec_txt.reshape(1, -1)])
            self.emb_imagem = np.vstack([self.emb_imagem, vec_img.reshape(1, -1)])
            self.tem_imagem = np.append(self.tem_imagem, True)

        self.metas.append(meta_obj)

        salvar_npz_atomico(
            self.indice_path,
            modelo=np.array(self.modelo_siglip),
            ids=self.ids,
            emb_texto=self.emb_texto,
            emb_imagem=self.emb_imagem,
            tem_imagem=self.tem_imagem,
        )

        return meta_obj
