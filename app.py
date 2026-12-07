import logging
import sys
from PySide6.QtWidgets import QApplication

from ui import JanelaPrincipal


def main() -> None:
    """Configura logging e inicializa a aplicação desktop GeoGuessr Country Finder."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    app = QApplication(sys.argv)
    janela = JanelaPrincipal()
    janela.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
