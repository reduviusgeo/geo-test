import io
import json
import os
import re
import time
import numpy as np
import ollama
import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoProcessor

from database import DB_PATH, carregar_todas_metas, salvar_meta
from geolocalizador import GeolocalizadorStreetCLIP
from paises import normalizar_nome_pais, slug_pais

INDICE_PATH = "indice_siglip.npz"
MODELO_SIGLIP_PADRAO = "google/siglip-base-patch16-384"

# Pesos da Solução 1: priorizar descrição textual (objeto do meta) sobre foto inteira
PESO_SIGLIP_TEXTO = 0.80
PESO_SIGLIP_IMAGEM = 0.20

# Limite mínimo de confiança (0..100) para o VLM confirmar um meta
VLM_CONFIANCA_MINIMA = 50

# Limites de validação de imagem
CENA_MIN_W, CENA_MIN_H = 200, 150
CENA_MAX_W, CENA_MAX_H = 7680, 4320
CENA_MAX_MB = 20

META_MIN_W, META_MIN_H = 120, 120
META_MAX_W, META_MAX_H = 4096, 4096
META_MAX_MB = 10
META_PADRAO_TAMANHO = (600, 338)  # 16:9, igual às figuras coletadas do Plonk It

EXTENSOES_VALIDAS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def extrair_tensor(saida):
    """Compatível com Transformers v4 e v5."""
    if isinstance(saida, torch.Tensor):
        return saida
    if hasattr(saida, "pooler_output") and saida.pooler_output is not None:
        return saida.pooler_output
    if hasattr(saida, "image_embeds") and saida.image_embeds is not None:
        return saida.image_embeds
    if hasattr(saida, "text_embeds") and saida.text_embeds is not None:
        return saida.text_embeds
    return saida[0]


def normalizar_vetor(vetor: np.ndarray) -> np.ndarray:
    norma = np.linalg.norm(vetor, axis=-1, keepdims=True)
    return vetor / np.clip(norma, 1e-12, None)


def zscore(valores: np.ndarray, mascara: np.ndarray | None = None) -> np.ndarray:
    resultado = np.zeros_like(valores, dtype=np.float32)
    if mascara is None:
        mascara = np.ones_like(valores, dtype=bool)
    validos = valores[mascara]
    if validos.size == 0:
        return resultado
    media = float(np.mean(validos))
    desvio = float(np.std(validos))
    if desvio < 1e-8:
        return resultado
    resultado[mascara] = (validos - media) / desvio
    return resultado


def validar_imagem(
    caminho: str,
    min_w: int,
    min_h: int,
    max_w: int,
    max_h: int,
    max_mb: int,
) -> tuple[bool, str, tuple[int, int] | None]:
    if not caminho or not os.path.exists(caminho):
        return False, "Arquivo não encontrado.", None

    ext = os.path.splitext(caminho)[1].lower()
    if ext not in EXTENSOES_VALIDAS:
        return False, f"Formato não suportado ({ext}). Use PNG, JPG, WEBP ou BMP.", None

    tamanho_mb = os.path.getsize(caminho) / (1024 * 1024)
    if tamanho_mb > max_mb:
        return False, f"Imagem muito pesada ({tamanho_mb:.1f} MB). Limite máximo: {max_mb} MB.", None

    try:
        with Image.open(caminho) as img:
            w, h = img.size
            img.verify()
    except Exception:
        return False, "Arquivo de imagem corrompido ou inválido.", None

    if w < min_w or h < min_h:
        return (
            False,
            f"Imagem muito pequena ({w}×{h}px). Mínimo permitido: {min_w}×{min_h}px.",
            (w, h),
        )
    if w > max_w or h > max_h:
        return (
            False,
            f"Imagem muito grande ({w}×{h}px). Máximo permitido: {max_w}×{max_h}px.",
            (w, h),
        )

    return True, "OK", (w, h)


def validar_imagem_cena(caminho: str) -> tuple[bool, str, tuple[int, int] | None]:
    return validar_imagem(caminho, CENA_MIN_W, CENA_MIN_H, CENA_MAX_W, CENA_MAX_H, CENA_MAX_MB)


def validar_imagem_meta(caminho: str) -> tuple[bool, str, tuple[int, int] | None]:
    return validar_imagem(caminho, META_MIN_W, META_MIN_H, META_MAX_W, META_MAX_H, META_MAX_MB)


def gerar_recortes(img: Image.Image) -> list[Image.Image]:
    w, h = img.size
    mx, my = w // 2, h // 2
    cx1, cx2 = int(w * 0.2), int(w * 0.8)
    cy1, cy2 = int(h * 0.2), int(h * 0.8)
    return [
        img,
        img.crop((0, 0, mx, my)),
        img.crop((mx, 0, w, my)),
        img.crop((0, my, mx, h)),
        img.crop((mx, my, w, h)),
        img.crop((cx1, cy1, cx2, cy2)),
    ]


def preparar_imagem_ollama(img: Image.Image, max_lado: int = 640) -> bytes:
    copia = img.copy()
    copia.thumbnail((max_lado, max_lado), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    copia.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def detectar_modelo_ollama() -> str | None:
    """Prefere qwen3-vl:2b-instruct se disponível, depois qwen2.5vl:3b, gemma3:4b, qwen3-vl:2b."""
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
    except Exception:
        return None


class MotorGeoMeta:
    """
    Pipeline Híbrido (Caminho B):
    1. StreetCLIP prevê a probabilidade entre TODOS os 139 países do GeoGuessr.
    2. SigLIP busca metas locais filtrando apenas pelos Top países previstos pelo StreetCLIP.
    3. VLM (Ollama) verifica visualmente os metas candidatos e descarta falsos positivos.
    """

    def __init__(self, db_path: str = DB_PATH, indice_path: str = INDICE_PATH):
        self.db_path = db_path
        self.indice_path = indice_path
        self.modelo_siglip = MODELO_SIGLIP_PADRAO
        self.geolocalizador = GeolocalizadorStreetCLIP()
        self.processor = None
        self.model = None
        self.ids: np.ndarray | None = None
        self.emb_texto: np.ndarray | None = None
        self.emb_imagem: np.ndarray | None = None
        self.tem_imagem: np.ndarray | None = None
        self.metas: list[dict] = []
        self._carregado = False

    def esta_carregado(self) -> bool:
        return self._carregado

    def carregar(self, callback_status=None):
        if self._carregado:
            return

        # 1. Carrega StreetCLIP (139 países)
        self.geolocalizador.carregar(callback_status=callback_status)

        # 2. Carrega banco e índice SigLIP de metas
        if callback_status:
            callback_status("Carregando índice local de metas...")

        por_id = carregar_todas_metas(self.db_path)

        if os.path.exists(self.indice_path):
            dados = np.load(self.indice_path, allow_pickle=False)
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
            callback_status("Carregando modelo SigLIP na CPU...")

        self.processor = AutoProcessor.from_pretrained(self.modelo_siglip)
        self.model = AutoModel.from_pretrained(self.modelo_siglip)
        self.model.eval()
        self._carregado = True

    def _codificar_texto(self, texto: str) -> np.ndarray:
        inputs = self.processor(
            text=[texto],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            feat = extrair_tensor(self.model.get_text_features(**inputs))
        return normalizar_vetor(feat.cpu().numpy().astype(np.float32))[0]

    def _codificar_imagens(self, imagens: list[Image.Image]) -> np.ndarray:
        inputs = self.processor(images=imagens, return_tensors="pt")
        with torch.no_grad():
            feat = extrair_tensor(self.model.get_image_features(**inputs))
        return normalizar_vetor(feat.cpu().numpy().astype(np.float32))

    def analisar_imagem(
        self,
        caminho_imagem: str,
        top_k: int = 12,
        usar_vlm: bool = True,
        callback_status=None,
    ) -> dict:
        if not self._carregado:
            self.carregar(callback_status=callback_status)

        t0 = time.time()
        img = Image.open(caminho_imagem).convert("RGB")

        # ------------------------------------------------------------------
        # ETAPA 1: Geolocalização global nos 139 países via StreetCLIP
        # ------------------------------------------------------------------
        if callback_status:
            callback_status("Identificando país entre os 139 territórios (StreetCLIP)...")

        paises_streetclip = self.geolocalizador.prever_paises(img, top_n=5)

        # Seleciona os Top 3 países (ou apenas Top 1-2 se o 1º tiver certeza muito alta)
        paises_alvo: list[str] = []
        if paises_streetclip:
            paises_alvo.append(paises_streetclip[0][0])
            for nome_p, pct_p in paises_streetclip[1:3]:
                if pct_p >= 5.0:
                    paises_alvo.append(nome_p)
        conjunto_alvos = set(paises_alvo)

        # Filtra índices do banco local apenas para os países previstos pelo StreetCLIP
        indices_permitidos = [
            i
            for i, m in enumerate(self.metas)
            if normalizar_nome_pais(m["pais"]) in conjunto_alvos
        ]

        # Se nenhum dos países previstos tiver metas cadastrados no banco ainda, não inventa metas de outro país
        if not indices_permitidos:
            paises_txt = ", ".join(f"{n} ({p:.1f}%)" for n, p in paises_streetclip[:3])
            aviso = (
                f"StreetCLIP identificou: {paises_txt}.\n\n"
                "Ainda não há metas cadastrados no banco local para esse(s) país(es). "
                "Você pode cadastrá-los na aba 'Adicionar Meta' ou raspar esses países depois."
            )
            return {
                "paises": paises_streetclip,
                "paises_alvo_metas": paises_alvo,
                "metas": [],
                "metas_descartadas": [],
                "vlm_filtrou": False,
                "sem_metas_no_banco": True,
                "analise_vlm": aviso,
                "modelo_vlm": None,
                "tempo_s": round(time.time() - t0, 1),
            }

        # ------------------------------------------------------------------
        # ETAPA 2: Busca de metas com SigLIP restrita aos países previstos
        # ------------------------------------------------------------------
        if callback_status:
            nomes_str = ", ".join(paises_alvo)
            callback_status(f"Buscando metas de {nomes_str} (SigLIP)...")

        recortes = gerar_recortes(img)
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

        # Pequeno bônus proporcional à probabilidade do país dada pelo StreetCLIP
        mapa_prob = dict(paises_streetclip)
        bonus_pais = np.array(
            [mapa_prob.get(normalizar_nome_pais(self.metas[int(i)]["pais"]), 0.0) / 100.0 for i in idx_arr],
            dtype=np.float32,
        )
        score_final = score_sub + 0.35 * bonus_pais

        ordem_sub = np.argsort(score_final)[::-1]
        top_sub = ordem_sub[: min(top_k, len(ordem_sub))]

        max_sc = float(score_final[top_sub[0]]) if len(top_sub) > 0 else 1.0
        min_sc = float(score_final[top_sub[-1]]) if len(top_sub) > 0 else 0.0
        span = max(max_sc - min_sc, 1e-6)

        candidatas = []
        for rank, pos in enumerate(top_sub, start=1):
            idx_global = int(idx_arr[int(pos)])
            m = dict(self.metas[idx_global])
            m["pais_normalizado"] = normalizar_nome_pais(m["pais"])
            m["rank"] = rank
            m["score"] = float(score_final[int(pos)])
            rel = 40.0 + 55.0 * ((m["score"] - min_sc) / span)
            m["relevancia_pct"] = round(float(np.clip(rel, 0.1, 99.9)), 1)
            candidatas.append(m)

        # ------------------------------------------------------------------
        # ETAPA 3: Filtro visual rigoroso com VLM (Ollama na GTX 1650)
        # ------------------------------------------------------------------
        analise_vlm = ""
        modelo_vlm_usado = None
        vlm_filtrou = False
        metas_finais = candidatas
        metas_descartadas = []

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
                except Exception as e:
                    analise_vlm = f"(Ollama indisponível no momento: {e})"
            else:
                analise_vlm = "(Nenhum modelo de visão encontrado no Ollama; exibindo metas do SigLIP.)"

        return {
            "paises": paises_streetclip,
            "paises_alvo_metas": paises_alvo,
            "metas": metas_finais,
            "metas_descartadas": metas_descartadas,
            "vlm_filtrou": vlm_filtrou,
            "sem_metas_no_banco": False,
            "analise_vlm": analise_vlm,
            "modelo_vlm": modelo_vlm_usado,
            "tempo_s": round(time.time() - t0, 1),
        }

    def _filtrar_com_vlm(self, modelo: str, imagem_bytes: bytes, candidatas: list[dict]) -> dict | None:
        lista_txt = "\n".join(
            f"{i}. ({c['pais_normalizado']}) {c['descricao'][:150]}"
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
            veredicto_str = m.group(2).upper()
            presente = veredicto_str in ("SIM", "YES")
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

        if not por_indice:
            return None

        confirmadas = []
        descartadas = []

        for i, cand in enumerate(candidatas, start=1):
            item = dict(cand)
            if i in por_indice:
                presente, conf, motivo = por_indice[i]
                ok = presente and conf >= VLM_CONFIANCA_MINIMA
            else:
                ok = False
                conf = 0.0
                motivo = "Detalhe específico não visível na imagem."

            item["vlm_confirmado"] = ok
            item["vlm_confianca"] = round(conf, 1)
            item["vlm_motivo"] = motivo or ("Confirmado visualmente na imagem." if ok else "Não visível na imagem.")

            if ok:
                item["relevancia_pct"] = round(float(np.clip(conf, 0.1, 99.9)), 1)
                confirmadas.append(item)
            else:
                descartadas.append(item)

        confirmadas.sort(key=lambda x: (x["vlm_confianca"], x["score"]), reverse=True)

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

    def adicionar_meta_manual(
        self,
        nome: str,
        pais: str,
        categoria: str,
        descricao: str,
        caminho_imagem_origem: str,
        callback_status=None,
    ) -> dict:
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

        img = Image.open(caminho_imagem_origem).convert("RGB")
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

        meta_obj = {
            "id": novo_id,
            "pais": pais,
            "regiao": None,
            "categoria": categoria,
            "descricao": descricao,
            "imagem_local": caminho_local,
            "fonte_url": "manual",
            "titulo": nome,
            "origem": "manual",
        }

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

        np.savez_compressed(
            self.indice_path,
            modelo=np.array(self.modelo_siglip),
            ids=self.ids,
            emb_texto=self.emb_texto,
            emb_imagem=self.emb_imagem,
            tem_imagem=self.tem_imagem,
        )

        return meta_obj
