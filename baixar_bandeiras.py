import io
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from PIL import Image, ImageDraw
from paises import CUSTOM_FLAG_URLS, FLAGCDN_CODES, PAISES_GEOGUESSR, slug_pais

PASTA_BANDEIRAS = os.path.join("assets", "bandeiras")
LARGURA_PADRAO = 320
ALTURA_PADRAO = 200
HEADERS = {"User-Agent": "GeoGuessrMetaApp/1.0 (https://localhost)"}


def normalizar_bandeira(img: Image.Image) -> Image.Image:
    """
    Normaliza a bandeira para uma proporção fixa (320x200) sem distorcer
    bandeiras não-retangulares (como Nepal ou Suíça).
    """
    img = img.convert("RGBA")
    w, h = img.size
    ratio = w / max(h, 1)

    # Bandeiras quadradas ou irregulares (Suíça ~1.0, Nepal ~0.82): centraliza sem distorcer
    if ratio < 1.15:
        canvas = Image.new("RGBA", (LARGURA_PADRAO, ALTURA_PADRAO), (0, 0, 0, 0))
        img.thumbnail((LARGURA_PADRAO, ALTURA_PADRAO), Image.Resampling.LANCZOS)
        ox = (LARGURA_PADRAO - img.width) // 2
        oy = (ALTURA_PADRAO - img.height) // 2
        canvas.paste(img, (ox, oy), img)
        return canvas

    # Bandeiras retangulares: ajusta para preencher exatamente 320x200
    return img.resize((LARGURA_PADRAO, ALTURA_PADRAO), Image.Resampling.LANCZOS)


def criar_bandeira_fallback(nome: str) -> Image.Image:
    """Fallback visual simples caso alguma bandeira falhe no download."""
    canvas = Image.new("RGBA", (LARGURA_PADRAO, ALTURA_PADRAO), (62, 68, 81, 255))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([2, 2, LARGURA_PADRAO - 3, ALTURA_PADRAO - 3], outline=(130, 140, 155, 255), width=2)
    return canvas


def baixar_uma(pais: str, forcar: bool = False) -> tuple[str, bool, str]:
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
                img = Image.open(io.BytesIO(resp.content))
                norm = normalizar_bandeira(img)
                norm.save(destino, format="PNG")
                return pais, True, "ok"
        except Exception:
            pass

    # Fallback para Portugal (para Açores/Madeira se Wikimedia bloquear rate-limit) ou genérico
    if pais in ("Azores", "Madeira"):
        try:
            # Desenha versão fiel estilizada caso Wikimedia dê 429
            canvas = Image.new("RGBA", (LARGURA_PADRAO, ALTURA_PADRAO), (0, 61, 165, 255))
            draw = ImageDraw.Draw(canvas)
            if pais == "Azores":
                # Bicolor vertical azul (2/5) e branco (3/5) com detalhe dourado central
                split = int(LARGURA_PADRAO * 0.4)
                draw.rectangle([0, 0, split, ALTURA_PADRAO], fill=(0, 51, 153, 255))
                draw.rectangle([split, 0, LARGURA_PADRAO, ALTURA_PADRAO], fill=(255, 255, 255, 255))
                draw.ellipse([split - 24, ALTURA_PADRAO // 2 - 24, split + 24, ALTURA_PADRAO // 2 + 24], fill=(245, 196, 0, 255))
            else:
                # Madeira: azul, amarelo, azul com cruz da Ordem de Cristo ao centro
                t = LARGURA_PADRAO // 3
                draw.rectangle([0, 0, t, ALTURA_PADRAO], fill=(0, 56, 168, 255))
                draw.rectangle([t, 0, 2 * t, ALTURA_PADRAO], fill=(255, 210, 0, 255))
                draw.rectangle([2 * t, 0, LARGURA_PADRAO, ALTURA_PADRAO], fill=(0, 56, 168, 255))
                cx, cy = LARGURA_PADRAO // 2, ALTURA_PADRAO // 2
                draw.rectangle([cx - 34, cy - 10, cx + 34, cy + 10], fill=(204, 0, 0, 255))
                draw.rectangle([cx - 10, cy - 34, cx + 10, cy + 34], fill=(204, 0, 0, 255))
                draw.rectangle([cx - 26, cy - 4, cx + 26, cy + 4], fill=(255, 255, 255, 255))
                draw.rectangle([cx - 4, cy - 26, cx + 4, cy + 26], fill=(255, 255, 255, 255))
            canvas.save(destino, format="PNG")
            return pais, True, "fallback_stylized"
        except Exception:
            pass

    criar_bandeira_fallback(pais).save(destino, format="PNG")
    return pais, False, "fallback"


def garantir_bandeiras():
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
    garantir_bandeiras()
