import logging
import os
import time
from typing import Callable
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from modelos import PrevisaoPais
from paises import ALIASES_PROMPT_CLIP, PAISES_GEOGUESSR
from visao_utils import (
    extrair_tensor,
    gerar_visoes_geolocalizacao,
    normalizar_vetor,
    salvar_npz_atomico,
    selecionar_dispositivo,
)

logger = logging.getLogger(__name__)

MODELO_STREETCLIP = "geolocal/StreetCLIP"
CACHE_PAISES_PATH = "indice_streetclip_paises.npz"
VERSAO_CACHE_STREETCLIP = "v3_prompt_ensemble"
CONFIANCA_MIN_SINGLE_VIEW = 65.0
MARGEM_MIN_SINGLE_VIEW = 20.0

TEMPLATES_PROMPT_STREETCLIP: tuple[str, ...] = (
    "A Street View photo in {pais}",
    "A photo of a street in {pais}",
    "A road in {pais}",
    "A rural area in {pais}",
    "An urban street in {pais}",
)


class GeolocalizadorStreetCLIP:
    """Classifica imagens de Street View entre os 139 territórios do GeoGuessr.

    Combina prompt ensembling em cache, inferência multi-view sem espelhamento e
    calibração de temperatura sobre embeddings normalizados do modelo StreetCLIP.

    Attributes:
        modelo_id: Identificador Hugging Face do modelo CLIP pré-treinado.
        cache_path: Caminho do arquivo `.npz` para cache dos embeddings textuais.
        paises: Lista ordenada dos 139 territórios suportados.
        device: Dispositivo de execução selecionado (`cuda` ou `cpu`).
        dtype: Precisão numérica utilizada na inferência (`float16` em CUDA, `float32` em CPU).
    """

    def __init__(
        self,
        modelo_id: str = MODELO_STREETCLIP,
        cache_path: str = CACHE_PAISES_PATH,
    ) -> None:
        """Inicializa o geolocalizador com carregamento preguiçoso do modelo.

        Args:
            modelo_id: Identificador do modelo StreetCLIP no Hugging Face.
            cache_path: Caminho do arquivo de cache dos embeddings dos países.
        """
        self.modelo_id = modelo_id
        self.cache_path = cache_path
        self.processor: CLIPProcessor | None = None
        self.model: CLIPModel | None = None
        self.paises: list[str] = list(PAISES_GEOGUESSR)
        self.emb_paises: np.ndarray | None = None
        self.logit_scale: float = 100.0
        self.device: torch.device = selecionar_dispositivo()
        self.dtype: torch.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self._carregado = False

    def esta_carregado(self) -> bool:
        """Indica se o modelo e o cache de países já estão prontos em memória.

        Returns:
            True quando `carregar` já foi concluído com sucesso.
        """
        return self._carregado

    def carregar(self, callback_status: Callable[[str], None] | None = None) -> None:
        """Carrega o modelo StreetCLIP no dispositivo alvo e prepara o cache textual.

        Args:
            callback_status: Função opcional chamada para reportar progresso na UI ou CLI.
        """
        if self._carregado:
            return

        if callback_status:
            callback_status("Carregando geolocalizador StreetCLIP (139 países)...")

        self.processor = CLIPProcessor.from_pretrained(self.modelo_id)
        self.model = CLIPModel.from_pretrained(self.modelo_id)
        self.model.to(device=self.device, dtype=self.dtype)
        self.model.eval()
        self.logit_scale = float(self.model.logit_scale.exp().item())

        if not self._carregar_cache_paises():
            if callback_status:
                callback_status("Gerando cache StreetCLIP para os 139 países (1ª vez)...")
            self._gerar_cache_paises()

        self._carregado = True

    def _mover_inputs(self, inputs: dict) -> dict[str, torch.Tensor]:
        """Move tensores de entrada para o dispositivo e dtype do modelo.

        Args:
            inputs: Dicionário de tensores retornado pelo `CLIPProcessor`.

        Returns:
            Dicionário com tensores alocados no dispositivo configurado.
        """
        return {
            chave: (
                valor.to(device=self.device, dtype=self.dtype)
                if valor.is_floating_point()
                else valor.to(device=self.device)
            )
            for chave, valor in inputs.items()
        }

    def _carregar_cache_paises(self) -> bool:
        """Tenta carregar o cache de embeddings de países validando modelo, lista e versão.

        Returns:
            True se o cache existir, estiver íntegro e corresponder à versão atual.
        """
        if not os.path.exists(self.cache_path):
            return False
        try:
            with np.load(self.cache_path, allow_pickle=False) as dados:
                if "versao_cache" not in dados or str(dados["versao_cache"]) != VERSAO_CACHE_STREETCLIP:
                    return False
                if str(dados["modelo"]) != self.modelo_id:
                    return False
                paises_cache = [str(p) for p in dados["paises"]]
                if paises_cache != self.paises:
                    return False
                self.emb_paises = dados["emb_paises"].astype(np.float32)
                return True
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Cache StreetCLIP inválido ou incompatível; será regenerado: %s", exc)
            return False

    def _gerar_cache_paises(self) -> None:
        """Computa embeddings médios com prompt ensembling e salva o cache atomicamente.

        Para cada país, combina `TEMPLATES_PROMPT_STREETCLIP` com seus aliases em
        `ALIASES_PROMPT_CLIP`, calcula os vetores em lotes na GPU/CPU e normaliza a média
        para que a etapa de inferência não pague nenhum custo extra pelos prompts múltiplos.
        """
        assert self.processor is not None and self.model is not None

        prompts_por_pais: list[list[str]] = []
        todos_prompts: list[str] = []
        for pais in self.paises:
            nomes = ALIASES_PROMPT_CLIP.get(pais, [pais])
            grupo = [
                template.format(pais=nome)
                for nome in nomes
                for template in TEMPLATES_PROMPT_STREETCLIP
            ]
            prompts_por_pais.append(grupo)
            todos_prompts.extend(grupo)

        lotes: list[np.ndarray] = []
        tamanho_lote = 64
        for inicio in range(0, len(todos_prompts), tamanho_lote):
            fatia = todos_prompts[inicio : inicio + tamanho_lote]
            inputs = self.processor(text=fatia, padding=True, truncation=True, return_tensors="pt")
            inputs_dev = self._mover_inputs(inputs)
            with torch.inference_mode():
                feat = extrair_tensor(self.model.get_text_features(**inputs_dev))
            lotes.append(normalizar_vetor(feat.float().cpu().numpy().astype(np.float32)))

        matriz_prompts = np.vstack(lotes)
        vetores_pais: list[np.ndarray] = []
        cursor = 0
        for grupo in prompts_por_pais:
            qtd = len(grupo)
            media_pais = np.mean(matriz_prompts[cursor : cursor + qtd], axis=0, keepdims=True)
            vetores_pais.append(normalizar_vetor(media_pais)[0])
            cursor += qtd

        self.emb_paises = np.vstack(vetores_pais).astype(np.float32)
        salvar_npz_atomico(
            self.cache_path,
            versao_cache=np.array(VERSAO_CACHE_STREETCLIP),
            modelo=np.array(self.modelo_id),
            paises=np.array(self.paises),
            emb_paises=self.emb_paises,
        )

    def _codificar_lote_imagens(self, imagens: list[Image.Image]) -> np.ndarray:
        """Codifica uma lista de imagens PIL para vetores L2-normalizados no espaço CLIP.

        Args:
            imagens: Lista de imagens PIL a processar em lote.

        Returns:
            Matriz `float32` normalizada onde cada linha representa uma imagem.
        """
        assert self.processor is not None and self.model is not None

        inputs = self.processor(images=imagens, return_tensors="pt")
        inputs_dev = self._mover_inputs(inputs)
        with torch.inference_mode():
            feats = extrair_tensor(self.model.get_image_features(**inputs_dev))
        return normalizar_vetor(feats.float().cpu().numpy().astype(np.float32))

    def _codificar_visoes(
        self,
        img: Image.Image,
        usar_multiview: bool,
        remover_hud: bool,
    ) -> np.ndarray:
        """Gera o embedding agregado da imagem usando uma ou múltiplas visões.

        Args:
            img: Imagem PIL a codificar.
            usar_multiview: Quando True, agrega visões sem espelhamento ponderadas.
            remover_hud: Quando True, aplica aparo suave de HUD em telas widescreen.

        Returns:
            Vetor unitário `float32` representando a imagem no espaço CLIP.
        """
        if usar_multiview:
            imagens, pesos = gerar_visoes_geolocalizacao(img, remover_hud=remover_hud)
        else:
            imagens = [img.convert("RGB")]
            pesos = np.array([1.0], dtype=np.float32)

        vecs = self._codificar_lote_imagens(imagens)
        combinado = (pesos @ vecs).reshape(1, -1)
        return normalizar_vetor(combinado)[0]

    def _calcular_previsoes(
        self,
        vec_img: np.ndarray,
        top_n: int,
        temperatura: float,
    ) -> list[PrevisaoPais]:
        """Calcula probabilidades calibradas via softmax sobre os embeddings dos países.

        Args:
            vec_img: Vetor unitário `float32` da imagem codificada.
            top_n: Quantidade máxima de países retornados.
            temperatura: Fator de suavização dos logits no softmax.

        Returns:
            Lista ordenada de `PrevisaoPais` com confiança percentual entre 0.1 e 99.9.
        """
        assert self.emb_paises is not None

        escala_calibrada = self.logit_scale / max(temperatura, 1e-3)
        logits = (self.emb_paises @ vec_img) * escala_calibrada
        shifted = logits - np.max(logits)
        exps = np.exp(shifted)
        probs = (exps / np.sum(exps)) * 100.0

        ordem = np.argsort(probs)[::-1]
        resultado: list[PrevisaoPais] = []
        for idx in ordem[:top_n]:
            pct = float(probs[idx])
            if len(resultado) > 0 and pct < 0.1:
                break
            resultado.append(
                PrevisaoPais(
                    pais=self.paises[int(idx)],
                    confianca_pct=round(float(np.clip(pct, 0.1, 99.9)), 1),
                )
            )
        return resultado

    def prever_paises(
        self,
        img: Image.Image,
        top_n: int = 5,
        temperatura: float = 1.15,
        usar_multiview: bool = True,
        remover_hud: bool = True,
        multiview_adaptativo: bool = True,
    ) -> list[PrevisaoPais]:
        """Prevê os países mais prováveis entre os 139 territórios do GeoGuessr.

        No modo adaptativo, codifica primeiro a visão principal (`visoes[0]`) para responder
        rapidamente quando o Top-1 já atinge `CONFIANCA_MIN_SINGLE_VIEW` com margem mínima
        `MARGEM_MIN_SINGLE_VIEW`. Em caso ambíguo, codifica apenas os recortes restantes e
        reaproveita o embedding da primeira visão sem recomputá-la.

        Args:
            img: Imagem PIL da cena de Street View.
            top_n: Quantidade máxima de países retornados no ranking.
            temperatura: Fator de suavização dos logits no softmax para calibrar confianças.
            usar_multiview: Ativa agregação multi-view para cobrir laterais widescreen.
            remover_hud: Apara topo/base em capturas widescreen para reduzir ruído de HUD.
            multiview_adaptativo: Quando True, evita multi-view se a visão única já for conclusiva.

        Returns:
            Lista ordenada de `PrevisaoPais` com confiança percentual entre 0.1 e 99.9.
        """
        if not self._carregado:
            self.carregar()

        if usar_multiview and multiview_adaptativo:
            visoes, pesos = gerar_visoes_geolocalizacao(img, remover_hud=remover_hud)
            vec_0 = self._codificar_lote_imagens([visoes[0]])[0]
            preds_unico = self._calcular_previsoes(vec_0, top_n=max(top_n, 2), temperatura=temperatura)
            if preds_unico:
                top1 = preds_unico[0].confianca_pct
                margem = top1 - preds_unico[1].confianca_pct if len(preds_unico) > 1 else top1
                if top1 >= CONFIANCA_MIN_SINGLE_VIEW and margem >= MARGEM_MIN_SINGLE_VIEW:
                    return preds_unico[:top_n]

            if len(visoes) > 1:
                vecs_rest = self._codificar_lote_imagens(visoes[1:])
                vecs = np.vstack([vec_0.reshape(1, -1), vecs_rest])
                combinado = (pesos @ vecs).reshape(1, -1)
                vec_mv = normalizar_vetor(combinado)[0]
                return self._calcular_previsoes(vec_mv, top_n=top_n, temperatura=temperatura)
            return preds_unico[:top_n]

        vec_img = self._codificar_visoes(img, usar_multiview=usar_multiview, remover_hud=remover_hud)
        return self._calcular_previsoes(vec_img, top_n=top_n, temperatura=temperatura)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    t0 = time.time()
    geo = GeolocalizadorStreetCLIP()
    geo.carregar(callback_status=print)
    print(f"StreetCLIP pronto em {time.time() - t0:.1f}s (cache em '{CACHE_PAISES_PATH}').")

    amostras = [
        "imagens/brasil/brasil_2.png",
        "imagens/brasil/brasil_3.png",
        "imagens/japao/japao_2.png",
        "imagens/islandia/islandia_2.png",
    ]
    for arq in amostras:
        if os.path.exists(arq):
            t1 = time.time()
            pred = geo.prever_paises(Image.open(arq), top_n=4)
            print(f"\n{arq} ({time.time() - t1:.2f}s) -> {pred}")
