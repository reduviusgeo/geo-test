import os
import time
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from paises import PAISES_GEOGUESSR

MODELO_STREETCLIP = "geolocal/StreetCLIP"
CACHE_PAISES_PATH = "indice_streetclip_paises.npz"


def _extrair_tensor(saida):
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


def _normalizar(vetor: np.ndarray) -> np.ndarray:
    norma = np.linalg.norm(vetor, axis=-1, keepdims=True)
    return vetor / np.clip(norma, 1e-12, None)


class GeolocalizadorStreetCLIP:
    """
    Classifica uma imagem de Street View entre todos os 139 países/territórios do GeoGuessr
    usando o modelo pré-treinado geolocal/StreetCLIP (treinado em 1,1M de fotos do Street View).
    Os embeddings textuais dos 139 países são salvos em cache para inferência rápida na CPU.
    """

    def __init__(self, modelo_id: str = MODELO_STREETCLIP, cache_path: str = CACHE_PAISES_PATH):
        self.modelo_id = modelo_id
        self.cache_path = cache_path
        self.processor: CLIPProcessor | None = None
        self.model: CLIPModel | None = None
        self.paises: list[str] = list(PAISES_GEOGUESSR)
        self.emb_paises: np.ndarray | None = None
        self.logit_scale: float = 100.0
        self._carregado = False

    def esta_carregado(self) -> bool:
        return self._carregado

    def carregar(self, callback_status=None):
        if self._carregado:
            return

        if callback_status:
            callback_status("Carregando geolocalizador StreetCLIP (139 países)...")

        self.processor = CLIPProcessor.from_pretrained(self.modelo_id)
        self.model = CLIPModel.from_pretrained(self.modelo_id)
        self.model.eval()
        self.logit_scale = float(self.model.logit_scale.exp().item())

        if not self._carregar_cache_paises():
            if callback_status:
                callback_status("Gerando cache StreetCLIP para os 139 países (1ª vez)...")
            self._gerar_cache_paises()

        self._carregado = True

    def _carregar_cache_paises(self) -> bool:
        if not os.path.exists(self.cache_path):
            return False
        try:
            dados = np.load(self.cache_path, allow_pickle=False)
            if str(dados["modelo"]) != self.modelo_id:
                return False
            paises_cache = [str(p) for p in dados["paises"]]
            if paises_cache != self.paises:
                return False
            self.emb_paises = dados["emb_paises"].astype(np.float32)
            return True
        except Exception:
            return False

    def _gerar_cache_paises(self):
        # Processa os 139 países em lotes pequenos na CPU
        vetores = []
        lote = 32
        for i in range(0, len(self.paises), lote):
            nomes = self.paises[i : i + lote]
            inputs = self.processor(text=nomes, padding=True, truncation=True, return_tensors="pt")
            with torch.no_grad():
                feat = _extrair_tensor(self.model.get_text_features(**inputs))
            vetores.append(_normalizar(feat.cpu().numpy().astype(np.float32)))

        self.emb_paises = np.vstack(vetores).astype(np.float32)
        np.savez_compressed(
            self.cache_path,
            modelo=np.array(self.modelo_id),
            paises=np.array(self.paises),
            emb_paises=self.emb_paises,
        )

    def prever_paises(self, img: Image.Image, top_n: int = 5) -> list[tuple[str, float]]:
        """
        Retorna os top_n países mais prováveis entre os 139 do GeoGuessr com % entre 0.1 e 99.9.
        """
        if not self._carregado:
            self.carregar()

        inputs = self.processor(images=img.convert("RGB"), return_tensors="pt")
        with torch.no_grad():
            feat_img = _extrair_tensor(self.model.get_image_features(**inputs))
        vec_img = _normalizar(feat_img.cpu().numpy().astype(np.float32))[0]

        logits = (self.emb_paises @ vec_img) * self.logit_scale
        shifted = logits - np.max(logits)
        exps = np.exp(shifted)
        probs = (exps / np.sum(exps)) * 100.0

        ordem = np.argsort(probs)[::-1]
        resultado: list[tuple[str, float]] = []
        for idx in ordem[:top_n]:
            pct = float(probs[idx])
            # Mantém o top 1 sempre presente; demais entram se >= 0.1%
            if len(resultado) > 0 and pct < 0.1:
                break
            resultado.append((self.paises[int(idx)], round(float(np.clip(pct, 0.1, 99.9)), 1)))

        return resultado


if __name__ == "__main__":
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
