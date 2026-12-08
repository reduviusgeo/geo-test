import argparse
import os
import time
from dataclasses import dataclass
from PIL import Image, UnidentifiedImageError

from paises import PAISES_GEOGUESSR, normalizar_nome_pais
from validacao import EXTENSOES_VALIDAS


@dataclass(frozen=True)
class AmostraBenchmark:
    """Representa uma imagem de teste associada ao país esperado.

    Attributes:
        caminho: Caminho completo do arquivo de imagem.
        pais_esperado: Nome oficial do país normalizado a partir do nome da pasta.
    """

    caminho: str
    pais_esperado: str


def coletar_amostras(pasta_raiz: str) -> tuple[list[AmostraBenchmark], list[str]]:
    """Varre subpastas de um diretório rotulado e retorna amostras válidas para avaliação.

    Args:
        pasta_raiz: Diretório contendo subpastas nomeadas com cada país.

    Returns:
        Tupla `(amostras, avisos)` onde `amostras` lista os arquivos encontrados e `avisos`
        indica pastas cujo nome não corresponde a nenhum território oficial do GeoGuessr.
    """
    if not os.path.isdir(pasta_raiz):
        return [], []

    oficiais = set(PAISES_GEOGUESSR)
    amostras: list[AmostraBenchmark] = []
    avisos: list[str] = []

    for entrada in sorted(os.listdir(pasta_raiz)):
        subpasta = os.path.join(pasta_raiz, entrada)
        if not os.path.isdir(subpasta):
            continue

        pais_norm = normalizar_nome_pais(entrada)
        if pais_norm not in oficiais:
            avisos.append(entrada)

        for nome_arq in sorted(os.listdir(subpasta)):
            caminho_arq = os.path.join(subpasta, nome_arq)
            if not os.path.isfile(caminho_arq):
                continue
            ext = os.path.splitext(nome_arq)[1].lower()
            if ext in EXTENSOES_VALIDAS:
                amostras.append(AmostraBenchmark(caminho=caminho_arq, pais_esperado=pais_norm))

    return amostras, avisos


def avaliar_configuracao(
    geo,
    amostras: list[AmostraBenchmark],
    nome_cenario: str,
    usar_multiview: bool,
    remover_hud: bool,
    temperatura: float,
    priorizar_microestados: bool = False,
    usar_ensemble_gps: bool = True,
) -> dict[str, float]:
    """Executa inferência em todas as amostras e calcula métricas Top-1, Top-3, Top-5 e latência.

    Args:
        geo: Instância carregada de `GeolocalizadorStreetCLIP`.
        amostras: Lista de amostras rotuladas.
        nome_cenario: Rótulo exibido no resumo da execução.
        usar_multiview: Habilita ou desabilita agregação multi-view.
        remover_hud: Habilita ou desabilita corte suave de HUD em telas widescreen.
        temperatura: Fator de temperatura passado ao `prever_paises`.

    Returns:
        Dicionário com métricas calculadas (`top1`, `top3`, `top5`, `latencia_ms`, `validas`).
    """
    acertos_top1 = 0
    acertos_top3 = 0
    acertos_top5 = 0
    total_validas = 0
    soma_tempo = 0.0

    for amostra in amostras:
        try:
            with Image.open(amostra.caminho) as arq:
                img = arq.convert("RGB")
        except (UnidentifiedImageError, OSError):
            continue

        t0 = time.perf_counter()
        preds = geo.prever_paises(
            img,
            top_n=5,
            temperatura=temperatura,
            usar_multiview=usar_multiview,
            remover_hud=remover_hud,
            priorizar_microestados=priorizar_microestados,
            usar_ensemble_gps=usar_ensemble_gps,
        )
        soma_tempo += time.perf_counter() - t0
        total_validas += 1

        paises_previstos = [p.pais for p in preds]
        if paises_previstos[:1] == [amostra.pais_esperado]:
            acertos_top1 += 1
        if amostra.pais_esperado in paises_previstos[:3]:
            acertos_top3 += 1
        if amostra.pais_esperado in paises_previstos[:5]:
            acertos_top5 += 1

    if total_validas == 0:
        return {"top1": 0.0, "top3": 0.0, "top5": 0.0, "latencia_ms": 0.0, "validas": 0}

    top1 = (acertos_top1 / total_validas) * 100.0
    top3 = (acertos_top3 / total_validas) * 100.0
    top5 = (acertos_top5 / total_validas) * 100.0
    lat_ms = (soma_tempo / total_validas) * 1000.0

    print(
        f"[{nome_cenario}] Amostras: {total_validas} | "
        f"Top-1: {top1:.1f}% | Top-3: {top3:.1f}% | Top-5: {top5:.1f}% | "
        f"Latência média: {lat_ms:.0f} ms"
    )
    return {
        "top1": top1,
        "top3": top3,
        "top5": top5,
        "latencia_ms": lat_ms,
        "validas": float(total_validas),
    }


def main() -> None:
    """Executa o benchmark de acurácia em um diretório de imagens organizadas por país."""
    parser = argparse.ArgumentParser(
        description="Avalia acurácia Top-1/Top-3/Top-5 e latência do GeolocalizadorStreetCLIP."
    )
    parser.add_argument(
        "--pasta",
        default="dataset_teste",
        help="Diretório com subpastas por país (padrão: dataset_teste)",
    )
    parser.add_argument(
        "--comparar-baseline",
        action="store_true",
        help="Compara o modo single-view original contra o modo multi-view atual",
    )
    parser.add_argument(
        "--sem-hud",
        action="store_true",
        help="Desativa remoção suave de HUD no cenário atual",
    )
    parser.add_argument(
        "--temperatura",
        type=float,
        default=1.15,
        help="Temperatura aplicada ao softmax no cenário atual (padrão: 1.15)",
    )
    parser.add_argument(
        "--sem-ensemble",
        action="store_true",
        help="Desativa o ensemble GeoCLIP GPS (usa apenas StreetCLIP)",
    )
    parser.add_argument(
        "--priorizar-microestados",
        action="store_true",
        help="Mantém peso total para microestados e ilhas raras (modo mapas comunitários)",
    )
    args = parser.parse_args()

    amostras, avisos = coletar_amostras(args.pasta)
    if avisos:
        print(f"Aviso: subpastas não reconhecidas na lista oficial: {', '.join(avisos)}")

    if not amostras:
        print(
            f"Nenhuma imagem encontrada em '{args.pasta}'.\n"
            "Para executar o benchmark, organize prints por país em subpastas, por exemplo:\n"
            f"  {args.pasta}/Brazil/print_01.png\n"
            f"  {args.pasta}/Japan/print_01.png"
        )
        return

    from geolocalizador import GeolocalizadorStreetCLIP

    geo = GeolocalizadorStreetCLIP(usar_ensemble_gps=not args.sem_ensemble)
    geo.carregar(callback_status=print)

    if args.comparar_baseline:
        base = avaliar_configuracao(
            geo=geo,
            amostras=amostras,
            nome_cenario="Baseline Single-View (sem ensemble)",
            usar_multiview=False,
            remover_hud=False,
            temperatura=1.0,
            priorizar_microestados=True,
            usar_ensemble_gps=False,
        )
        atual = avaliar_configuracao(
            geo=geo,
            amostras=amostras,
            nome_cenario="Atual Ensemble + Multi-View",
            usar_multiview=True,
            remover_hud=not args.sem_hud,
            temperatura=args.temperatura,
            priorizar_microestados=args.priorizar_microestados,
            usar_ensemble_gps=not args.sem_ensemble,
        )
        print(
            f"\nDelta Top-1: {atual['top1'] - base['top1']:+.1f} p.p. | "
            f"Top-3: {atual['top3'] - base['top3']:+.1f} p.p. | "
            f"Top-5: {atual['top5'] - base['top5']:+.1f} p.p."
        )
        return

    avaliar_configuracao(
        geo=geo,
        amostras=amostras,
        nome_cenario="Atual Ensemble + Multi-View",
        usar_multiview=True,
        remover_hud=not args.sem_hud,
        temperatura=args.temperatura,
        priorizar_microestados=args.priorizar_microestados,
        usar_ensemble_gps=not args.sem_ensemble,
    )


if __name__ == "__main__":
    main()
