import argparse
import logging
import sys

from motor import MotorGeoMeta
from validacao import validar_imagem_cena


def main() -> None:
    """Executa a análise CLI de uma imagem de Street View usando o `MotorGeoMeta`."""
    logging.basicConfig(level=logging.WARNING)

    parser = argparse.ArgumentParser(
        description="Analisa um print de GeoGuessr usando StreetCLIP + SigLIP (100% offline por padrão)."
    )
    parser.add_argument("imagem", help="Caminho da imagem/print para analisar")
    parser.add_argument("--top", type=int, default=10, help="Quantidade de metas candidatas (padrão: 10)")
    parser.add_argument(
        "--usar-vlm",
        action="store_true",
        help="Ativa verificação visual opcional das metas com modelo local via Ollama",
    )
    parser.add_argument(
        "--sem-multiview",
        action="store_true",
        help="Desativa agregação multi-view no StreetCLIP (usa apenas a imagem única)",
    )
    parser.add_argument(
        "--sem-hud",
        action="store_true",
        help="Não apara bordas de HUD em capturas widescreen",
    )
    args = parser.parse_args()

    ok, msg, _ = validar_imagem_cena(args.imagem)
    if not ok:
        print(f"Erro: {msg}")
        sys.exit(1)

    motor = MotorGeoMeta()
    resultado = motor.analisar_imagem(
        caminho_imagem=args.imagem,
        top_k=args.top,
        usar_vlm=args.usar_vlm,
        usar_multiview=not args.sem_multiview,
        remover_hud=not args.sem_hud,
        callback_status=print,
    )

    print("\n=== Países Mais Prováveis (StreetCLIP) ===")
    for rank, prev in enumerate(resultado.paises, start=1):
        print(f"  [{rank}] {prev.pais:28s} {prev.confianca_pct:5.1f}%")

    if resultado.sem_metas_no_banco:
        print(f"\n{resultado.analise_vlm}")
    else:
        print(f"\n=== Top {len(resultado.metas)} Metas ({', '.join(resultado.paises_alvo_metas)}) ===")
        for meta in resultado.metas:
            resumo = meta.descricao[:110] + ("..." if len(meta.descricao) > 110 else "")
            print(
                f"  [{meta.rank:2d}] ({meta.pais_normalizado}) "
                f"rel={meta.relevancia_pct:4.1f}% score={meta.score:+.2f} | {resumo}"
            )
            if meta.vlm_motivo:
                print(f"       VLM: {meta.vlm_motivo}")

        if resultado.analise_vlm:
            print(f"\n{resultado.analise_vlm}")

    print(f"\nTempo total: {resultado.tempo_s:.1f}s")


if __name__ == "__main__":
    main()
