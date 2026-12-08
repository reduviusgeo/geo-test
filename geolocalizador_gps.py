import logging
import os
import time
from typing import Callable
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from paises import PAISES_GEOGUESSR, mapear_coordenada_para_pais
from visao_utils import (
    gerar_visoes_geolocalizacao,
    normalizar_vetor,
    salvar_npz_atomico,
    selecionar_dispositivo,
)

logger = logging.getLogger(__name__)

CACHE_GEOCLIP_PATH = "indice_geoclip_galeria.npz"
VERSAO_CACHE_GEOCLIP = "v1_geoclip_139"


class GeolocalizadorGeoCLIP:
    """Estima distribuição de probabilidades entre os 139 países usando o GeoCLIP (galeria GPS).

    Pré-computa uma única vez os embeddings da galeria de ~100 mil coordenadas GPS do GeoCLIP
    e o mapeamento offline de cada coordenada para os 139 territórios via `reverse_geocoder`.
    Em tempo de inferência mantém apenas o `image_encoder` em `float16` na GPU (economizando VRAM)
    e realiza o produto matricial contra a galeria em milissegundos.
    """

    def __init__(self, cache_path: str = CACHE_GEOCLIP_PATH) -> None:
        self.cache_path = cache_path
        self.paises: list[str] = list(PAISES_GEOGUESSR)
        self.device: torch.device = selecionar_dispositivo()
        self.dtype: torch.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.image_encoder = None
        self.emb_galeria: np.ndarray | None = None
        self.pais_idx_galeria: np.ndarray | None = None
        self.logit_scale: float = 10.0
        self._carregado = False

    def esta_carregado(self) -> bool:
        return self._carregado

    def carregar(self, callback_status: Callable[[str], None] | None = None) -> None:
        if self._carregado:
            return

        if callback_status:
            callback_status("Carregando geolocalizador GPS (GeoCLIP)...")

        from geoclip import GeoCLIP

        modelo_completo = GeoCLIP()
        modelo_completo.eval()
        self.logit_scale = float(modelo_completo.logit_scale.exp().item())

        if not self._carregar_cache_galeria():
            if callback_status:
                callback_status("Indexando galeria GPS do GeoCLIP para os 139 países (1ª vez)...")
            self._gerar_cache_galeria(modelo_completo)

        # Mantém apenas o image_encoder na GPU/CPU para economizar VRAM
        self.image_encoder = modelo_completo.image_encoder
        self.image_encoder.to(device=self.device, dtype=self.dtype)
        self.image_encoder.eval()
        del modelo_completo
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        self._carregado = True

    def _carregar_cache_galeria(self) -> bool:
        if not os.path.exists(self.cache_path):
            return False
        try:
            with np.load(self.cache_path, allow_pickle=False) as dados:
                if "versao_cache" not in dados or str(dados["versao_cache"]) != VERSAO_CACHE_GEOCLIP:
                    return False
                paises_cache = [str(p) for p in dados["paises"]]
                if paises_cache != self.paises:
                    return False
                self.emb_galeria = dados["emb_galeria"].astype(np.float32)
                self.pais_idx_galeria = dados["pais_idx_galeria"].astype(np.int16)
                if "logit_scale" in dados:
                    self.logit_scale = float(dados["logit_scale"])
                return True
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Cache GeoCLIP inválido ou incompatível; será regenerado: %s", exc)
            return False

    def _gerar_cache_galeria(self, modelo_completo) -> None:
        import reverse_geocoder as rg

        galeria_gps = modelo_completo.gps_gallery  # Tensor (N, 2) [lat, lon]
        coords_np = galeria_gps.detach().cpu().numpy().astype(np.float64)
        total = coords_np.shape[0]

        # 1. Mapeia cada coordenada da galeria para o índice do país oficial
        pais_para_idx = {pais: idx for idx, pais in enumerate(self.paises)}
        tuplas = [(float(lat), float(lon)) for lat, lon in coords_np]
        resultados_rg = rg.search(tuplas, mode=1)

        indices_pais = np.full(total, -1, dtype=np.int16)
        for i, res in enumerate(resultados_rg):
            lat, lon = tuplas[i]
            pais_oficial = mapear_coordenada_para_pais(
                cc=res.get("cc", ""),
                admin1=res.get("admin1", ""),
                lat=lat,
                lon=lon,
            )
            if pais_oficial is not None and pais_oficial in pais_para_idx:
                indices_pais[i] = pais_para_idx[pais_oficial]

        # Filtra apenas pontos pertencentes aos 139 territórios do GeoGuessr
        mascara_validos = indices_pais >= 0
        gps_validos = galeria_gps[mascara_validos]
        indices_validos = indices_pais[mascara_validos]

        # 2. Codifica a galeria GPS em lotes com o location_encoder
        loc_encoder = modelo_completo.location_encoder.to(self.device)
        loc_encoder.eval()
        lotes = []
        tam_lote = 4096
        with torch.inference_mode():
            for ini in range(0, gps_validos.shape[0], tam_lote):
                fatia = gps_validos[ini : ini + tam_lote].to(self.device)
                feats = F.normalize(loc_encoder(fatia), dim=1)
                lotes.append(feats.float().cpu().numpy().astype(np.float32))

        emb_mat = np.vstack(lotes).astype(np.float32)
        self.emb_galeria = emb_mat
        self.pais_idx_galeria = indices_validos

        salvar_npz_atomico(
            self.cache_path,
            versao_cache=np.array(VERSAO_CACHE_GEOCLIP),
            paises=np.array(self.paises),
            emb_galeria=emb_mat.astype(np.float16),
            pais_idx_galeria=indices_validos,
            logit_scale=np.array(self.logit_scale, dtype=np.float32),
        )

    def prever_distribuicao_paises(
        self,
        img: Image.Image,
        usar_multiview: bool = True,
        remover_hud: bool = True,
        top_k_gps: int = 300,
    ) -> np.ndarray:
        """Retorna distribuição de probabilidades (soma 1.0) sobre os 139 países.

        Args:
            img: Imagem PIL da cena de Street View.
            usar_multiview: Quando True, agrega visões sem espelhamento.
            remover_hud: Quando True, apara topo/base em capturas widescreen.
            top_k_gps: Quantidade de pontos GPS mais prováveis agregados por país.

        Returns:
            Vetor `float32` de tamanho `len(PAISES_GEOGUESSR)` somando 1.0.
        """
        if not self._carregado:
            self.carregar()

        assert self.image_encoder is not None
        assert self.emb_galeria is not None and self.pais_idx_galeria is not None

        if usar_multiview:
            visoes, pesos = gerar_visoes_geolocalizacao(img, remover_hud=remover_hud)
        else:
            visoes = [img.convert("RGB")]
            pesos = np.array([1.0], dtype=np.float32)

        pixel_values = self.image_encoder.image_processor(images=visoes, return_tensors="pt")["pixel_values"]
        pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)

        with torch.inference_mode():
            feats = F.normalize(self.image_encoder(pixel_values).float(), dim=1)
        vecs = feats.cpu().numpy().astype(np.float32)

        combinado = (pesos @ vecs).reshape(1, -1)
        vec_img = normalizar_vetor(combinado)[0]

        logits = (self.emb_galeria @ vec_img) * self.logit_scale

        # Agrega probabilidade dos Top-K pontos GPS mais próximos na galeria
        k = min(top_k_gps, logits.shape[0])
        top_idx = np.argpartition(logits, -k)[-k:]
        top_logits = logits[top_idx]
        shifted = top_logits - np.max(top_logits)
        exps = np.exp(shifted)
        probs_gps = exps / np.sum(exps)

        paises_top = self.pais_idx_galeria[top_idx]
        probs_pais = np.bincount(
            paises_top,
            weights=probs_gps,
            minlength=len(self.paises),
        ).astype(np.float32)

        soma = float(np.sum(probs_pais))
        if soma > 0.0:
            probs_pais /= soma
        else:
            probs_pais[:] = 1.0 / len(self.paises)

        return probs_pais


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    t0 = time.time()
    g = GeolocalizadorGeoCLIP()
    g.carregar(callback_status=print)
    print(f"GeoCLIP pronto em {time.time() - t0:.1f}s (device={g.device}, galeria={len(g.pais_idx_galeria)} pts)")

    for arq in ["imagens-teste/imagem1.jpg", "imagens-teste/imagem2.jpg", "imagens-teste/imagem3.jpg"]:
        if os.path.exists(arq):
            t1 = time.perf_counter()
            dist = g.prever_distribuicao_paises(Image.open(arq))
            top = np.argsort(dist)[::-1][:4]
            res = [(g.paises[int(i)], round(float(dist[int(i)]) * 100.0, 1)) for i in top]
            print(f"{arq} ({(time.perf_counter()-t1)*1000:.0f} ms) -> {res}")
