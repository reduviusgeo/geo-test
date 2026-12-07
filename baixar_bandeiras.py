import io
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from PIL import Image, ImageDraw, UnidentifiedImageError

from paises import CUSTOM_FLAG_URLS, FLAGCDN_CODES, PAISES_GEOGUESSR, slug_pais

logger = logging.getLogger(__name__)

PASTA_BANDEIRAS = os.path.join("assets", "bandeiras")
LARGURA_PADRAO = 320
ALTURA_PADRAO = 200
HEADERS = {"User-Agent": "GeoGuessrMetaApp/1.0 (https://localhost)"}


def normalizar_bandeira(img: Image.Image) -> Image.Image:
    """Normaliza a bandeira para 320x200 sem distorcer formatos quadrados ou irregulares.

    Bandeiras com proporção inferior a 1.15 (como Suíça e Nepal) são centralizadas
    em tela transparente; as demais preenchem o retângulo padrão.

    Args:
        img: Imagem PIL original da bandeira.

    Returns:
        Imagem PIL em RGBA com dimensões `320x200`.
    """
    img = img.convert("RGBA")
    w, h = img.size
    ratio = w / max(h, 1)

    if ratio < 1.15:
        canvas = Image.new("RGBA", (LARGURA_PADRAO, ALTURA_PADRAO), (0, 0, 0, 0))
        img.thumbnail((LARGURA_PADRAO, ALTURA_PADRAO), Image.Resampling.LANCZOS)
        ox = (LARGURA_PADRAO - img.width) // 2
        oy = (ALTURA_PADRAO - img.height) // 2
        canvas.paste(img, (ox, oy), img)
        return canvas

    return img.resize((LARGURA_PADRAO, ALTURA_PADRAO), Image.Resampling.LANCZOS)


def criar_bandeira_fallback() -> Image.Image:
    """Cria uma imagem neutra de fallback quando uma bandeira não puder ser baixada.

    Returns:
        Imagem PIL RGBA de dimensões `320x200` com borda discreta.
    """
    canvas = Image.new("RGBA", (LARGURA_PADRAO, ALTURA_PADRAO), (62, 68, 81, 255))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([2, 2, LARGURA_PADRAO - 3, ALTURA_PADRAO - 3], outline=(130, 140, 155, 255), width=2)
    return canvas


def _desenhar_bandeira_regional(pais: str) -> Image.Image:
    """Desenha versão estilizada de Açores ou Madeira caso a Wikimedia limite o acesso.

    Args:
        pais: `'Azores'` ou `'Madeira'`.

    Returns:
        Imagem PIL RGBA normalizada em `320x200`.
    """
    canvas = Image.new("RGBA", (LARGURA_PADRAO, ALTURA_PADRAO), (0, 61, 165, 255))
    draw = ImageDraw.Draw(canvas)
    if pais == "Azores":
        split = int(LARGURA_PADRAO * 0.4)
        draw.rectangle([0, 0, split, ALTURA_PADRAO], fill=(0, 51, 153, 255))
        draw.rectangle([split, 0, LARGURA_PADRAO, ALTURA_PADRAO], fill=(255, 255, 255, 255))
        draw.ellipse(
            [split - 24, ALTURA_PADRAO // 2 - 24, split + 24, ALTURA_PADRAO // 2 + 24],
            fill=(245, 196, 0, 255),
        )
        return canvas

    terco = LARGURA_PADRAO // 3
    draw.rectangle([0, 0, terco, ALTURA_PADRAO], fill=(0, 56, 168, 255))
    draw.rectangle([terco, 0, 2 * terco, ALTURA_PADRAO], fill=(255, 210, 0, 255))
    draw.rectangle([2 * terco, 0, LARGURA_PADRAO, ALTURA_PADRAO], fill=(0, 56, 168, 255))
    cx, cy = LARGURA_PADRAO // 2, ALTURA_PADRAO // 2
    draw.rectangle([cx - 34, cy - 10, cx + 34, cy + 10], fill=(204, 0, 0, 255))
    draw.rectangle([cx - 10, cy - 34, cx + 10, cy + 34], fill=(204, 0, 0, 255))
    draw.rectangle([cx - 26, cy - 4, cx + 26, cy + 4], fill=(255, 255, 255, 255))
    draw.rectangle([cx - 4, cy - 26, cx + 4, cy + 26], fill=(255, 255, 255, 255))
    return canvas


def baixar_uma(pais: str, forcar: bool = False) -> tuple[str, bool, str]:
    """Baixa e normaliza a bandeira de um país, usando cache local se já existir.

    Args:
        pais: Nome oficial do país em `PAISES_GEOGUESSR`.
        forcar: Quando True, ignora o cache local e baixa novamente.

    Returns:
        Tupla `(pais, sucesso, status)` descrevendo o resultado (`'cache'`, `'ok'`,
        `'fallback_stylized'` ou `'fallback'`).
    """
    destino = os.path.join(PASTA_BANDEIRAS, f"{slug_pais(pais)}.png")
    if not forcar and os.path.exists(destino) and os.path.getsize(destino) > 500:
        return pais, True, "cache"

    url = CUSTOM_FLAG_URLS.get(pais)
    if not url:
        code = FLAGCDN_CODES.get(pais)
        if code:
            url = f"https://flagcdn.com/w320/{code}.png"

    if url:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=12)
            if resp.status_code == 200 and len(resp.content) > 50:
                with Image.open(io.BytesIO(resp.content)) as img:
                    norm = normalizar_bandeira(img)
                norm.save(destino, format="PNG")
                return pais, True, "ok"
        except (requests.RequestException, UnidentifiedImageError, OSError, ValueError) as exc:
            logger.warning("Falha ao baixar bandeira de %s (%s): %s", pais, url, exc)

    if pais in ("Azores", "Madeira"):
        _desenhar_bandeira_regional(pais).save(destino, format="PNG")
        return pais, True, "fallback_stylized"

    criar_bandeira_fallback().save(destino, format="PNG")
    return pais, False, "fallback"


def garantir_bandeiras() -> None:
    """Baixa em paralelo todas as bandeiras dos 139 territórios para `assets/bandeiras`."""
    os.makedirs(PASTA_BANDEIRAS, exist_ok=True)
    ok = 0
    falhas = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futuros = [pool.submit(baixar_uma, p) for p in PAISES_GEOGUESSR]
        for fut in as_completed(futuros):
            pais, sucesso, status = fut.result()
            if sucesso:
                ok += 1
            else:
                falhas.append((pais, status))
    print(f"Bandeiras prontas: {ok}/{len(PAISES_GEOGUESSR)} em '{PASTA_BANDEIRAS}'")
    if falhas:
        print("Fallbacks:", falhas)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    garantir_bandeiras()
