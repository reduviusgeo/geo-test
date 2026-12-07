import os
from PIL import Image, UnidentifiedImageError

CENA_MIN_W, CENA_MIN_H = 200, 150
CENA_MAX_W, CENA_MAX_H = 7680, 4320
CENA_MAX_MB = 20

META_MIN_W, META_MIN_H = 120, 120
META_MAX_W, META_MAX_H = 4096, 4096
META_MAX_MB = 10
META_PADRAO_TAMANHO = (600, 338)

EXTENSOES_VALIDAS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def validar_imagem(
    caminho: str,
    min_w: int,
    min_h: int,
    max_w: int,
    max_h: int,
    max_mb: int,
) -> tuple[bool, str, tuple[int, int] | None]:
    """Valida existência, extensão, peso e dimensões de um arquivo de imagem.

    Mantido isolado de torch/transformers para que a interface gráfica valide entradas
    sem acionar importações pesadas de machine learning na inicialização.

    Args:
        caminho: Caminho do arquivo de imagem no disco.
        min_w: Largura mínima aceita em pixels.
        min_h: Altura mínima aceita em pixels.
        max_w: Largura máxima aceita em pixels.
        max_h: Altura máxima aceita em pixels.
        max_mb: Tamanho máximo permitido em megabytes.

    Returns:
        Tupla `(valido, mensagem, dimensoes)` onde `dimensoes` é `(largura, altura)`
        quando a leitura da imagem tiver sucesso.
    """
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
    except (UnidentifiedImageError, OSError, ValueError):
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
    """Valida uma imagem de cena Street View usando os limites padrão de cena.

    Args:
        caminho: Caminho do arquivo de imagem da cena.

    Returns:
        Tupla `(valido, mensagem, dimensoes)` conforme `validar_imagem`.
    """
    return validar_imagem(caminho, CENA_MIN_W, CENA_MIN_H, CENA_MAX_W, CENA_MAX_H, CENA_MAX_MB)


def validar_imagem_meta(caminho: str) -> tuple[bool, str, tuple[int, int] | None]:
    """Valida uma imagem de referência de meta usando os limites padrão de meta.

    Args:
        caminho: Caminho do arquivo de imagem de referência.

    Returns:
        Tupla `(valido, mensagem, dimensoes)` conforme `validar_imagem`.
    """
    return validar_imagem(caminho, META_MIN_W, META_MIN_H, META_MAX_W, META_MAX_H, META_MAX_MB)
