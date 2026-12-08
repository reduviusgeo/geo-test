import csv
import logging
import os
import time
from typing import Callable
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch import nn
from torchvision import transforms
from transformers import CLIPVisionConfig, CLIPVisionModel

from modelos import PrevisaoSubdivisao
from paises import PAISES_GEOGUESSR, mapear_coordenada_para_pais
from visao_utils import (
    gerar_visoes_geolocalizacao,
    salvar_npz_atomico,
    selecionar_dispositivo,
)

logger = logging.getLogger(__name__)

MODELO_OSV5M_REPO = "osv5m/baseline"
BACKBONE_OSV5M_CONFIG = "laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K"
QUADTREE_CSV_PATH = os.path.join("assets", "quadtree_10_1000.csv")
QUADTREE_CSV_URL = "https://raw.githubusercontent.com/gastruc/osv5m/main/utils/quadtree_10_1000.csv"
CACHE_OSV5M_PATH = "indice_osv5m_celulas.npz"
VERSAO_CACHE_OSV5M = "v1_osv5m_139_subdiv"
NUM_CELULAS_QUADTREE = 11399


class _MLPCentroidOSV5M(nn.Module):
    """Recria exatamente a cabeça MLPCentroid do osv5m/baseline para carregar os pesos oficiais."""

    def __init__(self, initial_dim: int = 1024, final_dim: int = NUM_CELULAS_QUADTREE * 3) -> None:
        super().__init__()
        self.classif = self._construir_mlp([initial_dim, 1024, 512, final_dim // 3])
        self.reg = self._construir_mlp([initial_dim, 1024, 512, 2 * final_dim // 3])

    @staticmethod
    def _construir_mlp(dims: list[int]) -> nn.Sequential:
        camadas: list[nn.Module] = [nn.LayerNorm(dims[0])]
        for i in range(len(dims) - 1):
            camadas.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                camadas.append(nn.GroupNorm(4, dims[i + 1]))
                camadas.append(nn.GELU())
        return nn.Sequential(*camadas)

    def forward_classif(self, cls_token: torch.Tensor) -> torch.Tensor:
        return self.classif(cls_token)


class _RedeOSV5MBaseline(nn.Module):
    """Wrapper minimalista para carregar backbone CLIP + cabeça QuadTree de osv5m/baseline."""

    def __init__(self, vision_config: CLIPVisionConfig) -> None:
        super().__init__()
        self.clip = CLIPVisionModel(vision_config)
        self.mid = _MLPCentroidOSV5M()

    def forward_logits(self, pixel_values: torch.Tensor) -> torch.Tensor:
        hidden = self.clip(pixel_values=pixel_values).last_hidden_state
        cls_token = hidden[:, 0, :]
        return self.mid.forward_classif(cls_token)


class GeolocalizadorOSV5M:
    """Executa inferência do modelo osv5m/baseline (treinado em 5 milhões de fotos de rua).

    Cada uma das 11.399 células QuadTree do modelo é mapeada offline via `reverse_geocoder`
    para seu país oficial (entre os 139 do GeoGuessr) e sua subdivisão de 1º nível
    (estado, província, oblast, kraj, prefeitura, etc.). Em uma única inferência produz
    tanto a distribuição sobre os 139 países quanto o ranking de subdivisões do país previsto.
    """

    def __init__(
        self,
        cache_path: str = CACHE_OSV5M_PATH,
        quadtree_csv: str = QUADTREE_CSV_PATH,
    ) -> None:
        self.cache_path = cache_path
        self.quadtree_csv = quadtree_csv
        self.paises: list[str] = list(PAISES_GEOGUESSR)
        self.device: torch.device = selecionar_dispositivo()
        self.dtype: torch.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.rede: _RedeOSV5MBaseline | None = None
        self.transform = transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ])
        self.pais_idx_celulas: np.ndarray | None = None
        self.subdiv_celulas: np.ndarray | None = None
        self.coords_celulas: np.ndarray | None = None
        self._carregado = False

    def esta_carregado(self) -> bool:
        return self._carregado

    def carregar(self, callback_status: Callable[[str], None] | None = None) -> None:
        if self._carregado:
            return

        if not self._carregar_cache_celulas():
            if callback_status:
                callback_status("Mapeando 11.399 células QuadTree do OSV-5M para países e subdivisões...")
            self._gerar_cache_celulas()

        if callback_status:
            callback_status(f"Carregando modelo OSV-5M baseline ({self.device.type.upper()})...")

        # Carrega apenas a config leve do CLIPVisionModel (sem baixar pesos extras do LAION)
        vision_cfg = CLIPVisionConfig.from_pretrained(BACKBONE_OSV5M_CONFIG)
        rede = _RedeOSV5MBaseline(vision_cfg)

        caminho_pesos = hf_hub_download(repo_id=MODELO_OSV5M_REPO, filename="pytorch_model.bin")
        bruto = torch.load(caminho_pesos, map_location="cpu", weights_only=True)
        if "state_dict" in bruto and isinstance(bruto["state_dict"], dict):
            bruto = bruto["state_dict"]

        # Mapeia prefixos oficiais do osv5m/baseline (compatível com Transformers v4 e v5)
        espera_vision_model = any(k.startswith("clip.vision_model.") for k in rede.state_dict().keys())
        mapeado: dict[str, torch.Tensor] = {}
        for k, v in bruto.items():
            chave = k
            if chave.startswith("model."):
                chave = chave[len("model."):]
            if chave.startswith("backbone.clip.vision_model."):
                sufixo = chave[len("backbone.clip.vision_model."):]
                destino = ("clip.vision_model." if espera_vision_model else "clip.") + sufixo
                mapeado[destino] = v
            elif chave.startswith("backbone.clip."):
                sufixo = chave[len("backbone.clip."):]
                mapeado["clip." + sufixo] = v
            elif chave.startswith("mid.classif.") or chave.startswith("mid.reg."):
                mapeado[chave] = v

        faltando, inesperadas = rede.load_state_dict(mapeado, strict=False)
        faltando_reais = [f for f in faltando if not f.endswith("position_ids")]
        if faltando_reais:
            raise RuntimeError(
                f"Falha ao mapear pesos do osv5m/baseline (chaves faltando: {faltando_reais[:5]})"
            )
        if inesperadas:
            logger.debug("Chaves extras ignoradas no osv5m/baseline: %d", len(inesperadas))

        del bruto, mapeado
        rede.to(device=self.device, dtype=self.dtype)
        rede.eval()
        self.rede = rede
        self._carregado = True

    def _garantir_quadtree_csv(self) -> None:
        if os.path.exists(self.quadtree_csv):
            return
        import requests

        os.makedirs(os.path.dirname(os.path.abspath(self.quadtree_csv)), exist_ok=True)
        resp = requests.get(QUADTREE_CSV_URL, timeout=20)
        resp.raise_for_status()
        with open(self.quadtree_csv, "wb") as f:
            f.write(resp.content)

    def _carregar_cache_celulas(self) -> bool:
        if not os.path.exists(self.cache_path):
            return False
        try:
            with np.load(self.cache_path, allow_pickle=False) as dados:
                if "versao_cache" not in dados or str(dados["versao_cache"]) != VERSAO_CACHE_OSV5M:
                    return False
                paises_cache = [str(p) for p in dados["paises"]]
                if paises_cache != self.paises:
                    return False
                self.pais_idx_celulas = dados["pais_idx_celulas"].astype(np.int16)
                self.subdiv_celulas = dados["subdiv_celulas"].astype(str)
                self.coords_celulas = dados["coords_celulas"].astype(np.float32)
                return len(self.pais_idx_celulas) == NUM_CELULAS_QUADTREE
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Cache OSV-5M inválido; será regenerado: %s", exc)
            return False

    def _gerar_cache_celulas(self) -> None:
        import reverse_geocoder as rg

        self._garantir_quadtree_csv()

        coords: list[tuple[float, float]] = []
        with open(self.quadtree_csv, "r", encoding="utf-8") as f:
            leitor = csv.DictReader(f)
            for row in leitor:
                coords.append((float(row["mean_lat"]), float(row["mean_lon"])))

        if len(coords) != NUM_CELULAS_QUADTREE:
            raise ValueError(f"Esperava {NUM_CELULAS_QUADTREE} células no quadtree, obteve {len(coords)}.")

        pais_para_idx = {pais: idx for idx, pais in enumerate(self.paises)}
        resultados_rg = rg.search(coords, mode=1)

        pais_idx = np.full(len(coords), -1, dtype=np.int16)
        subdivs: list[str] = []

        for i, res in enumerate(resultados_rg):
            lat, lon = coords[i]
            pais_oficial = mapear_coordenada_para_pais(
                cc=res.get("cc", ""),
                admin1=res.get("admin1", ""),
                lat=lat,
                lon=lon,
            )
            if pais_oficial is not None and pais_oficial in pais_para_idx:
                pais_idx[i] = pais_para_idx[pais_oficial]
            admin1 = (res.get("admin1") or "").strip()
            subdivs.append(admin1)

        self.pais_idx_celulas = pais_idx
        self.subdiv_celulas = np.array(subdivs, dtype="<U80")
        self.coords_celulas = np.array(coords, dtype=np.float32)

        salvar_npz_atomico(
            self.cache_path,
            versao_cache=np.array(VERSAO_CACHE_OSV5M),
            paises=np.array(self.paises),
            pais_idx_celulas=self.pais_idx_celulas,
            subdiv_celulas=self.subdiv_celulas,
            coords_celulas=self.coords_celulas,
        )

    def prever_celulas(
        self,
        img: Image.Image,
        usar_multiview: bool = True,
        remover_hud: bool = True,
        temperatura: float = 1.4,
    ) -> np.ndarray:
        """Retorna probabilidades normalizadas (soma 1.0) sobre todas as 11.399 células QuadTree."""
        if not self._carregado:
            self.carregar()

        assert self.rede is not None

        if usar_multiview:
            visoes, pesos = gerar_visoes_geolocalizacao(img, remover_hud=remover_hud)
        else:
            visoes = [img.convert("RGB")]
            pesos = np.array([1.0], dtype=np.float32)

        tensores = torch.stack([self.transform(v) for v in visoes], dim=0)
        tensores = tensores.to(device=self.device, dtype=self.dtype)

        with torch.inference_mode():
            logits = self.rede.forward_logits(tensores).float().cpu().numpy()

        # Média ponderada dos logits das visões com temperatura para calibrar subdivisões
        logits_comb = (pesos @ logits) / max(temperatura, 1e-3)
        shifted = logits_comb - np.max(logits_comb)
        exps = np.exp(shifted)
        return (exps / np.sum(exps)).astype(np.float64)

    def distribuicao_paises_de_celulas(
        self,
        probs_celulas: np.ndarray,
        expoente_densidade: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Agrega probabilidades das 11.399 células para os 139 países corrigindo viés de cobertura.

        Divide a soma de cada país por `contagem_celulas ** expoente_densidade` para que países
        com milhares de células no Mapillary (ex.: EUA, França) não dominem países com poucas
        células (ex.: Botsuana, Paraguai). Retorna também uma máscara booleana indicando quais
        países possuem cobertura real no OSV-5M (os sem células se abstêm no ensemble).
        """
        assert self.pais_idx_celulas is not None

        validas = self.pais_idx_celulas >= 0
        idx_validos = self.pais_idx_celulas[validas]
        n_paises = len(self.paises)

        contagens = np.bincount(idx_validos, minlength=n_paises).astype(np.float64)
        mascara_coberto = contagens > 0

        soma_probs = np.bincount(
            idx_validos,
            weights=probs_celulas[validas],
            minlength=n_paises,
        ).astype(np.float64)

        probs_pais = np.zeros(n_paises, dtype=np.float64)
        denom = np.power(np.maximum(contagens, 1.0), expoente_densidade)
        probs_pais[mascara_coberto] = soma_probs[mascara_coberto] / denom[mascara_coberto]

        soma = float(np.sum(probs_pais))
        if soma > 0.0:
            probs_pais /= soma
        else:
            probs_pais[:] = 1.0 / n_paises
        return probs_pais, mascara_coberto

    def prever_subdivisoes_do_pais(
        self,
        probs_celulas: np.ndarray,
        pais_alvo: str,
        top_n: int = 4,
    ) -> list[PrevisaoSubdivisao]:
        """Calcula as subdivisões (estados/províncias/oblasts/krajs) mais prováveis dentro de um país."""
        assert self.pais_idx_celulas is not None and self.subdiv_celulas is not None

        if pais_alvo not in self.paises:
            return []

        idx_pais = self.paises.index(pais_alvo)
        mascara = self.pais_idx_celulas == idx_pais
        if not np.any(mascara):
            return []

        somas: dict[str, float] = {}
        for prob, subdiv in zip(probs_celulas[mascara], self.subdiv_celulas[mascara]):
            nome = str(subdiv).strip()
            if not nome:
                continue
            somas[nome] = somas.get(nome, 0.0) + float(prob)

        if not somas:
            return []

        total = sum(somas.values())
        if total <= 0.0:
            return []

        ordenados = sorted(somas.items(), key=lambda x: x[1], reverse=True)
        resultado: list[PrevisaoSubdivisao] = []
        for nome, val in ordenados[:top_n]:
            pct = (val / total) * 100.0
            if len(resultado) > 0 and pct < 0.5:
                break
            resultado.append(
                PrevisaoSubdivisao(
                    subdivisao=nome,
                    pais=pais_alvo,
                    confianca_pct=round(float(np.clip(pct, 0.1, 99.9)), 1),
                )
            )
        return resultado


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    t0 = time.time()
    osv = GeolocalizadorOSV5M()
    osv.carregar(callback_status=print)
    print(f"OSV-5M pronto em {time.time() - t0:.1f}s (device={osv.device})")

    for arq in [
        "imagens-teste/imagem1.jpg",
        "imagens-teste/imagem2.jpg",
        "imagens-teste/imagem3.jpg",
        "imagens-teste/imagem4.jpg",
        "imagens-teste/imagem5.jpg",
        "imagens-teste/imagem6.jpg",
    ]:
        if os.path.exists(arq):
            t1 = time.perf_counter()
            pc = osv.prever_celulas(Image.open(arq))
            pp = osv.distribuicao_paises_de_celulas(pc)
            top = np.argsort(pp)[::-1][:3]
            paises_str = [(osv.paises[int(i)], round(float(pp[int(i)]) * 100.0, 1)) for i in top]
            subs = osv.prever_subdivisoes_do_pais(pc, osv.paises[int(top[0])], top_n=3)
            subs_str = [(s.subdivisao, s.confianca_pct) for s in subs]
            print(f"{arq} ({(time.perf_counter()-t1)*1000:.0f} ms) -> Paises: {paises_str} | Subdiv: {subs_str}")
