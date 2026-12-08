import logging
import os
import time
from typing import Callable
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from modelos import PrevisaoPais, PrevisaoSubdivisao
from paises import ALIASES_PROMPT_CLIP, MICROTERRITORIOS, PAISES_GEOGUESSR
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

# Pesos calibrados do Ensemble (0.60 StreetCLIP + 0.25 OSV-5M + 0.15 GeoCLIP)
PESO_ENSEMBLE_OSV5M_PADRAO = 0.25
PESO_ENSEMBLE_GPS_PADRAO = 0.15
PENALIDADE_LOGIT_MICROESTADO = 1.65

TEMPLATES_PROMPT_STREETCLIP: tuple[str, ...] = (
    "A Street View photo in {pais}",
    "A photo of a street in {pais}",
    "A road in {pais}",
    "A rural area in {pais}",
    "An urban street in {pais}",
)


class GeolocalizadorStreetCLIP:
    """Classifica imagens de Street View entre os 139 territórios e suas subdivisões.

    Combina prompt ensembling em cache (StreetCLIP), inferência multi-view sem espelhamento,
    ensemble com `osv5m/baseline` (5M de fotos de rua + 11.399 células QuadTree para países
    e subdivisões) e `GeoCLIP` (galeria GPS), além do ajuste alternável de microestados.
    """

    def __init__(
        self,
        modelo_id: str = MODELO_STREETCLIP,
        cache_path: str = CACHE_PAISES_PATH,
        usar_ensemble_gps: bool = True,
        usar_osv5m: bool = True,
    ) -> None:
        self.modelo_id = modelo_id
        self.cache_path = cache_path
        self.usar_ensemble_gps = usar_ensemble_gps
        self.usar_osv5m = usar_osv5m
        self.processor: CLIPProcessor | None = None
        self.model: CLIPModel | None = None
        self.paises: list[str] = list(PAISES_GEOGUESSR)
        self.emb_paises: np.ndarray | None = None
        self.logit_scale: float = 100.0
        self.device: torch.device = selecionar_dispositivo()
        self.dtype: torch.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self._mascara_microestados: np.ndarray = np.array(
            [p in MICROTERRITORIOS for p in self.paises], dtype=bool
        )
        self.osv5m = None
        self.geoclip = None
        self._carregado = False

    def esta_carregado(self) -> bool:
        return self._carregado

    def carregar(self, callback_status: Callable[[str], None] | None = None) -> None:
        if self._carregado:
            return

        if callback_status:
            callback_status(f"Carregando StreetCLIP ({self.device.type.upper()})...")

        self.processor = CLIPProcessor.from_pretrained(self.modelo_id)
        self.model = CLIPModel.from_pretrained(self.modelo_id)
        self.model.to(device=self.device, dtype=self.dtype)
        self.model.eval()
        self.logit_scale = float(self.model.logit_scale.exp().item())

        if not self._carregar_cache_paises():
            if callback_status:
                callback_status("Gerando cache StreetCLIP para os 139 países (1ª vez)...")
            self._gerar_cache_paises()

        if self.usar_osv5m:
            try:
                from geolocalizador_osv5m import GeolocalizadorOSV5M

                self.osv5m = GeolocalizadorOSV5M()
                self.osv5m.carregar(callback_status=callback_status)
            except Exception as exc:
                logger.warning("OSV-5M indisponível; continuando sem ele: %s", exc)
                self.osv5m = None

        if self.usar_ensemble_gps:
            try:
                from geolocalizador_gps import GeolocalizadorGeoCLIP

                self.geoclip = GeolocalizadorGeoCLIP()
                self.geoclip.carregar(callback_status=callback_status)
            except Exception as exc:
                logger.warning("GeoCLIP indisponível; continuando sem ele: %s", exc)
                self.geoclip = None

        self._carregado = True

    def _mover_inputs(self, inputs: dict) -> dict[str, torch.Tensor]:
        return {
            chave: (
                valor.to(device=self.device, dtype=self.dtype)
                if valor.is_floating_point()
                else valor.to(device=self.device)
            )
            for chave, valor in inputs.items()
        }

    def _carregar_cache_paises(self) -> bool:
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
        if usar_multiview:
            imagens, pesos = gerar_visoes_geolocalizacao(img, remover_hud=remover_hud)
        else:
            imagens = [img.convert("RGB")]
            pesos = np.array([1.0], dtype=np.float32)

        vecs = self._codificar_lote_imagens(imagens)
        combinado = (pesos @ vecs).reshape(1, -1)
        return normalizar_vetor(combinado)[0]

    def _calcular_probabilidades_streetclip(
        self,
        vec_img: np.ndarray,
        temperatura: float,
    ) -> np.ndarray:
        assert self.emb_paises is not None

        escala_calibrada = self.logit_scale / max(temperatura, 1e-3)
        logits = (self.emb_paises @ vec_img) * escala_calibrada
        shifted = logits - np.max(logits)
        exps = np.exp(shifted)
        return (exps / np.sum(exps)).astype(np.float64)

    def _aplicar_prior_e_formatar(
        self,
        probs: np.ndarray,
        top_n: int,
        priorizar_microestados: bool,
        penalidade_micro: float = PENALIDADE_LOGIT_MICROESTADO,
    ) -> list[PrevisaoPais]:
        dist = np.clip(probs.astype(np.float64), 1e-9, 1.0)
        if not priorizar_microestados and penalidade_micro > 0.0:
            log_p = np.log(dist)
            log_p[self._mascara_microestados] -= penalidade_micro
            log_p -= np.max(log_p)
            exps = np.exp(log_p)
            dist = exps / np.sum(exps)
        else:
            dist = dist / np.sum(dist)

        pcts = dist * 100.0
        ordem = np.argsort(pcts)[::-1]
        resultado: list[PrevisaoPais] = []
        for idx in ordem[:top_n]:
            pct = float(pcts[idx])
            if len(resultado) > 0 and pct < 0.1:
                break
            resultado.append(
                PrevisaoPais(
                    pais=self.paises[int(idx)],
                    confianca_pct=round(float(np.clip(pct, 0.1, 99.9)), 1),
                )
            )
        return resultado

    @staticmethod
    def combinar_probabilidades_multiplas(
        fontes: list[tuple[np.ndarray, float, np.ndarray | None]],
    ) -> np.ndarray:
        """Combina distribuições de múltiplos modelos via média linear ponderada com abstenção.

        Quando `mascara_coberto` é informada e False em algum país (ex.: países sem células
        no QuadTree do OSV-5M), aquele modelo se abstém e os pesos restantes são renormalizados.
        """
        n = fontes[0][0].shape[0]
        num = np.zeros(n, dtype=np.float64)
        den = np.zeros(n, dtype=np.float64)

        for item in fontes:
            if len(item) == 2:
                probs, peso = item
                mascara = None
            else:
                probs, peso, mascara = item
            if peso <= 0.0:
                continue
            p = np.clip(probs.astype(np.float64), 0.0, 1.0)
            soma_p = float(np.sum(p))
            if soma_p > 0.0:
                p = p / soma_p
            if mascara is None:
                num += peso * p
                den += peso
            else:
                m = mascara.astype(bool)
                num[m] += peso * p[m]
                den[m] += peso

        valido = den > 0.0
        comb = np.zeros(n, dtype=np.float64)
        comb[valido] = num[valido] / den[valido]

        soma = float(np.sum(comb))
        if soma > 0.0:
            comb /= soma
        else:
            comb[:] = 1.0 / n
        return comb

    @staticmethod
    def combinar_probabilidades_ensemble(
        probs_street: np.ndarray,
        probs_gps: np.ndarray,
        peso_gps: float = PESO_ENSEMBLE_GPS_PADRAO,
    ) -> np.ndarray:
        return GeolocalizadorStreetCLIP.combinar_probabilidades_multiplas(
            [(probs_street, 1.0 - peso_gps, None), (probs_gps, peso_gps, None)]
        )

    def _obter_probs_streetclip_adaptativo(
        self,
        img: Image.Image,
        temperatura: float,
        usar_multiview: bool,
        remover_hud: bool,
        multiview_adaptativo: bool,
    ) -> np.ndarray:
        if usar_multiview and multiview_adaptativo:
            visoes, pesos = gerar_visoes_geolocalizacao(img, remover_hud=remover_hud)
            vec_0 = self._codificar_lote_imagens([visoes[0]])[0]
            probs_0 = self._calcular_probabilidades_streetclip(vec_0, temperatura=temperatura)
            ordenados = np.sort(probs_0)[::-1] * 100.0
            top1 = float(ordenados[0])
            margem = float(ordenados[0] - ordenados[1]) if len(ordenados) > 1 else top1
            if top1 >= CONFIANCA_MIN_SINGLE_VIEW and margem >= MARGEM_MIN_SINGLE_VIEW:
                return probs_0

            if len(visoes) > 1:
                vecs_rest = self._codificar_lote_imagens(visoes[1:])
                vecs = np.vstack([vec_0.reshape(1, -1), vecs_rest])
                combinado = (pesos @ vecs).reshape(1, -1)
                vec_mv = normalizar_vetor(combinado)[0]
                return self._calcular_probabilidades_streetclip(vec_mv, temperatura=temperatura)
            return probs_0

        vec_img = self._codificar_visoes(img, usar_multiview=usar_multiview, remover_hud=remover_hud)
        return self._calcular_probabilidades_streetclip(vec_img, temperatura=temperatura)

    def prever_localizacao(
        self,
        img: Image.Image,
        top_n: int = 5,
        top_n_subdivisoes: int = 4,
        temperatura: float = 1.15,
        usar_multiview: bool = True,
        remover_hud: bool = True,
        multiview_adaptativo: bool = True,
        priorizar_microestados: bool = False,
        usar_ensemble_gps: bool | None = None,
        usar_osv5m: bool | None = None,
        peso_osv5m: float = PESO_ENSEMBLE_OSV5M_PADRAO,
        peso_gps: float = PESO_ENSEMBLE_GPS_PADRAO,
        penalidade_micro: float = PENALIDADE_LOGIT_MICROESTADO,
    ) -> tuple[list[PrevisaoPais], list[PrevisaoSubdivisao]]:
        """Prevê países (Ensemble StreetCLIP + OSV-5M + GeoCLIP) e subdivisões do país líder."""
        if not self._carregado:
            self.carregar()

        probs_street = self._obter_probs_streetclip_adaptativo(
            img=img,
            temperatura=temperatura,
            usar_multiview=usar_multiview,
            remover_hud=remover_hud,
            multiview_adaptativo=multiview_adaptativo,
        )

        ativar_osv = self.usar_osv5m if usar_osv5m is None else usar_osv5m
        ativar_gps = self.usar_ensemble_gps if usar_ensemble_gps is None else usar_ensemble_gps

        probs_celulas_osv: np.ndarray | None = None
        fontes: list[tuple[np.ndarray, float, np.ndarray | None]] = []

        w_osv = peso_osv5m if (ativar_osv and self.osv5m is not None and self.osv5m.esta_carregado()) else 0.0
        w_gps = peso_gps if (ativar_gps and self.geoclip is not None and self.geoclip.esta_carregado()) else 0.0
        w_street = max(1.0 - w_osv - w_gps, 0.05)

        fontes.append((probs_street, w_street, None))

        if w_osv > 0.0 and self.osv5m is not None:
            probs_celulas_osv = self.osv5m.prever_celulas(
                img,
                usar_multiview=usar_multiview,
                remover_hud=remover_hud,
            )
            probs_osv, mascara_osv = self.osv5m.distribuicao_paises_de_celulas(probs_celulas_osv)
            fontes.append((probs_osv, w_osv, mascara_osv))

        if w_gps > 0.0 and self.geoclip is not None:
            probs_gps = self.geoclip.prever_distribuicao_paises(
                img,
                usar_multiview=usar_multiview,
                remover_hud=remover_hud,
            )
            fontes.append((probs_gps, w_gps, None))

        if len(fontes) > 1:
            probs_comb = self.combinar_probabilidades_multiplas(fontes)
        else:
            probs_comb = probs_street

        paises = self._aplicar_prior_e_formatar(
            probs_comb,
            top_n=top_n,
            priorizar_microestados=priorizar_microestados,
            penalidade_micro=penalidade_micro,
        )

        subdivisoes: list[PrevisaoSubdivisao] = []
        if paises and probs_celulas_osv is not None and self.osv5m is not None:
            subdivisoes = self.osv5m.prever_subdivisoes_do_pais(
                probs_celulas_osv,
                pais_alvo=paises[0].pais,
                top_n=top_n_subdivisoes,
            )

        return paises, subdivisoes

    def prever_paises(
        self,
        img: Image.Image,
        top_n: int = 5,
        temperatura: float = 1.15,
        usar_multiview: bool = True,
        remover_hud: bool = True,
        multiview_adaptativo: bool = True,
        priorizar_microestados: bool = False,
        usar_ensemble_gps: bool | None = None,
        usar_osv5m: bool | None = None,
        peso_osv5m: float = PESO_ENSEMBLE_OSV5M_PADRAO,
        peso_gps: float = PESO_ENSEMBLE_GPS_PADRAO,
        penalidade_micro: float = PENALIDADE_LOGIT_MICROESTADO,
    ) -> list[PrevisaoPais]:
        """Wrapper compatível que retorna apenas a lista ordenada de PrevisaoPais."""
        paises, _ = self.prever_localizacao(
            img=img,
            top_n=top_n,
            temperatura=temperatura,
            usar_multiview=usar_multiview,
            remover_hud=remover_hud,
            multiview_adaptativo=multiview_adaptativo,
            priorizar_microestados=priorizar_microestados,
            usar_ensemble_gps=usar_ensemble_gps,
            usar_osv5m=usar_osv5m,
            peso_osv5m=peso_osv5m,
            peso_gps=peso_gps,
            penalidade_micro=penalidade_micro,
        )
        return paises
