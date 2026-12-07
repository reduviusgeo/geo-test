import io
import os
import tempfile
import numpy as np
import torch
from PIL import Image


def selecionar_dispositivo() -> torch.device:
    """Seleciona automaticamente CUDA quando disponível, ou CPU como fallback.

    Returns:
        Instância de `torch.device` apontando para `cuda` ou `cpu`.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def extrair_tensor(saida) -> torch.Tensor:
    """Extrai o tensor de embeddings de saídas do Transformers v4 e v5.

    Args:
        saida: Tensor direto ou objeto de saída (`ModelOutput`/tupla) do Hugging Face.

    Returns:
        Tensor contendo os embeddings extraídos.
    """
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
    """Normaliza vetores pela norma L2 evitando divisão por zero.

    Args:
        vetor: Array NumPy 1D ou 2D cujas linhas serão normalizadas.

    Returns:
        Array NumPy com norma unitária no último eixo.
    """
    norma = np.linalg.norm(vetor, axis=-1, keepdims=True)
    return vetor / np.clip(norma, 1e-12, None)


def zscore(valores: np.ndarray, mascara: np.ndarray | None = None) -> np.ndarray:
    """Padroniza pontuações via z-score para combinar canais de escalas distintas.

    Args:
        valores: Vetor de pontuações brutas.
        mascara: Máscara booleana opcional indicando elementos válidos no cálculo.

    Returns:
        Vetor `float32` padronizado, mantendo zero onde a máscara for falsa.
    """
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


def salvar_npz_atomico(caminho: str, **arrays: np.ndarray) -> None:
    """Grava arrays compactados em `.npz` de forma atômica no mesmo diretório.

    Cria um arquivo temporário terminado em `.tmp.npz` para evitar que `np.savez_compressed`
    anexe outra extensão e substitui o destino via `os.replace` evitando corrupção parcial.

    Args:
        caminho: Caminho final desejado para o arquivo `.npz`.
        **arrays: Pares nome=array a serem persistidos no arquivo compactado.
    """
    diretorio = os.path.dirname(os.path.abspath(caminho))
    os.makedirs(diretorio, exist_ok=True)
    fd, caminho_tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".tmp.npz", dir=diretorio)
    os.close(fd)
    try:
        np.savez_compressed(caminho_tmp, **arrays)
        os.replace(caminho_tmp, caminho)
    except BaseException:
        if os.path.exists(caminho_tmp):
            os.remove(caminho_tmp)
        raise


def gerar_recortes_siglip(img: Image.Image) -> list[Image.Image]:
    """Gera cena inteira e 5 recortes locais para capturar detalhes de metas no SigLIP.

    Args:
        img: Imagem PIL em RGB.

    Returns:
        Lista com 6 imagens: cena inteira, 4 quadrantes e recorte central.
    """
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


def gerar_visoes_geolocalizacao(
    img: Image.Image,
    remover_hud: bool = True,
) -> tuple[list[Image.Image], np.ndarray]:
    """Gera múltiplas visões sem espelhamento para preservar campo visual no StreetCLIP.

    Em imagens widescreen (16:9), o center-crop padrão do CLIP descarta cerca de 44% das
    laterais onde ficam placas, postes e bolardos. Nunca aplica espelhamento horizontal para
    não inverter mão de direção ou escrita. Quando `remover_hud` está ativo em telas
    widescreen, apara 7% do topo e 10% da base para atenuar bússola, placar e minimapa.

    Args:
        img: Imagem PIL da cena de Street View.
        remover_hud: Se True, aplica aparo suave vertical em capturas widescreen.

    Returns:
        Tupla `(visoes, pesos)` com a lista de imagens PIL e vetor `float32` normalizado
        somando 1.0.
    """
    cena = img.convert("RGB")
    w, h = cena.size

    if remover_hud and (w / max(h, 1)) >= 1.4 and h >= 200:
        topo = int(h * 0.07)
        base = int(h * 0.90)
        if base - topo >= 120:
            cena = cena.crop((0, topo, w, base))
            w, h = cena.size

    proporcao = w / max(h, 1)
    if proporcao >= 1.35:
        lado = min(w, h)
        centro_x = max(0, (w - lado) // 2)
        dir_x = max(0, w - lado)
        visoes = [
            cena,
            cena.crop((0, 0, lado, lado)),
            cena.crop((centro_x, 0, centro_x + lado, lado)),
            cena.crop((dir_x, 0, w, lado)),
        ]
        pesos = np.array([0.35, 0.20, 0.25, 0.20], dtype=np.float32)
        return visoes, pesos

    cx1, cy1 = int(w * 0.10), int(h * 0.10)
    cx2, cy2 = int(w * 0.90), int(h * 0.90)
    visoes = [cena, cena.crop((cx1, cy1, cx2, cy2))]
    pesos = np.array([0.65, 0.35], dtype=np.float32)
    return visoes, pesos


def preparar_imagem_ollama(img: Image.Image, max_lado: int = 640) -> bytes:
    """Redimensiona e codifica imagem em JPEG para inferência eficiente no Ollama.

    Args:
        img: Imagem PIL original.
        max_lado: Dimensão máxima de largura ou altura em pixels.

    Returns:
        Bytes JPEG prontos para envio ao cliente Ollama.
    """
    copia = img.copy()
    copia.thumbnail((max_lado, max_lado), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    copia.save(buf, format="JPEG", quality=88)
    return buf.getvalue()
