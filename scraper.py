import argparse
import logging
import os
import time
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup
from playwright.sync_api import Page, TimeoutError as PlaywrightTimeoutError, sync_playwright

from database import meta_existe, salvar_meta
from paises import normalizar_nome_pais

logger = logging.getLogger(__name__)

BASE_URL = "https://www.plonkit.net"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

ALVOS_PADRAO: list[str] = [
    "brazil",
    "japan",
    "iceland",
    "romania",
    "south-africa",
    "australia",
    "united-states",
]

SLUGS_PLONKIT: dict[str, str] = {
    "united-states": "United States of America",
    "uk": "United Kingdom",
    "south-korea": "South Korea",
    "south-africa": "South Africa",
}


def resolver_nome_pais_slug(slug: str) -> str:
    """Converte o slug de URL do Plonk It para o nome oficial normalizado do país.

    Args:
        slug: Segmento da URL do Plonk It (ex.: `'brazil'`, `'south-africa'`).

    Returns:
        Nome oficial normalizado do país.
    """
    chave = slug.strip().lower().strip("/")
    if chave in SLUGS_PLONKIT:
        return SLUGS_PLONKIT[chave]
    return normalizar_nome_pais(chave.replace("-", " "))


def baixar_imagem(url_img: str | None, pais: str, indice: int) -> str | None:
    """Baixa a imagem de referência de uma meta raspada para a pasta local do país.

    Args:
        url_img: URL absoluta da imagem ou None.
        pais: Nome do país usado na organização das pastas.
        indice: Índice sequencial do bloco raspado na página.

    Returns:
        Caminho local salvo em disco, ou None em caso de URL ausente ou falha HTTP/I/O.
    """
    if not url_img:
        return None

    pasta_pais = os.path.join("imagens", pais.lower().replace(" ", "_"))
    os.makedirs(pasta_pais, exist_ok=True)

    extensao = url_img.split(".")[-1].split("?")[0]
    if len(extensao) > 4:
        extensao = "png"

    caminho_local = os.path.join(pasta_pais, f"{pais.lower().replace(' ', '_')}_{indice}.{extensao}")

    try:
        resp = requests.get(url_img, headers=HEADERS, timeout=10)
        if resp.status_code == 200:
            with open(caminho_local, "wb") as f:
                f.write(resp.content)
            return caminho_local
    except (requests.RequestException, OSError) as exc:
        logger.warning("Erro ao baixar %s: %s", url_img, exc)
    return None


def coletar_pais(page: Page, pais: str, url: str) -> None:
    """Raspa os blocos de metas do Plonk It para um país evitando duplicatas no SQLite.

    Args:
        page: Página aberta do Playwright para renderização JavaScript.
        pais: Nome do país associado às metas coletadas.
        url: URL do guia do país no site Plonk It.
    """
    print(f"Coletando {pais} ({url})...")
    try:
        page.goto(url, wait_until="networkidle")
        page.wait_for_selector("div.flex.gap-8.items-start", timeout=15000)
    except PlaywrightTimeoutError as exc:
        logger.warning("Timeout ao carregar página de %s (%s): %s", pais, url, exc)
        return

    soup = BeautifulSoup(page.content(), "html.parser")
    blocos = soup.select("div.flex.gap-8.items-start")
    print(f"Encontrados {len(blocos)} blocos em {pais}.")

    novos = 0
    ignorados = 0
    for i, bloco in enumerate(blocos):
        tag_desc = bloco.select_one("p")
        tag_img = bloco.select_one("img")
        tag_link = bloco.select_one("a[href]")

        if not tag_desc:
            continue

        descricao = " ".join(tag_desc.get_text().split())
        if not descricao:
            continue

        if meta_existe(pais, descricao):
            ignorados += 1
            continue

        img_url = None
        if tag_img and tag_img.has_attr("src"):
            img_url = urljoin(BASE_URL, str(tag_img["src"]))

        fonte = str(tag_link["href"]) if tag_link else url
        img_local = baixar_imagem(img_url, pais, i)

        salvar_meta(
            pais=pais,
            regiao=None,
            categoria="Geral",
            descricao=descricao,
            imagem_url=img_url,
            imagem_local=img_local,
            fonte_url=fonte,
        )
        novos += 1
        time.sleep(0.2)

    print(f"  {pais}: {novos} novos salvos, {ignorados} duplicados ignorados.")


def main() -> None:
    """Executa a raspagem para slugs informados na CLI ou para `ALVOS_PADRAO`."""
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(
        description="Coleta metas do Plonk It (plonkit.net/<slug>) para o banco local metas.db."
    )
    parser.add_argument(
        "paises",
        nargs="*",
        help="Slugs dos países no Plonk It (ex.: brazil romania japan). Padrão: lista principal.",
    )
    args = parser.parse_args()

    slugs = [s.strip().lower().strip("/") for s in args.paises if s.strip()] or ALVOS_PADRAO

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        for slug in slugs:
            pais = resolver_nome_pais_slug(slug)
            url = f"{BASE_URL}/{slug}"
            coletar_pais(page, pais, url)
            time.sleep(2)

        browser.close()
    print("Coleta finalizada!")


if __name__ == "__main__":
    main()
