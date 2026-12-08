import os
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from modelos import MetaRanqueada, PrevisaoPais
from paises import slug_pais
from ui.temas import obter_paleta
from validacao import (
    CENA_MAX_H,
    CENA_MAX_MB,
    CENA_MAX_W,
    CENA_MIN_H,
    CENA_MIN_W,
)

PASTA_BANDEIRAS = os.path.join("assets", "bandeiras")


class DialogoImagemAltaRes(QDialog):
    """Janela modal para inspeção da imagem carregada em alta resolução com zoom."""

    def __init__(self, caminho_imagem: str, tema_escuro: bool, parent=None) -> None:
        """Constrói o visualizador com controles de ajuste, zoom real e roda do mouse.

        Args:
            caminho_imagem: Caminho da imagem a exibir.
            tema_escuro: Indica se o tema escuro está ativo.
            parent: Widget pai opcional.
        """
        super().__init__(parent)
        self.setWindowTitle("Visualização em Alta Resolução")
        self.resize(1200, 780)
        self.pixmap_original = QPixmap(caminho_imagem)
        self.escala = 1.0
        self.ajustar_tela = True

        t = obter_paleta(tema_escuro)
        self.setStyleSheet(f"QDialog {{ background-color: {t['bg']}; color: {t['text']}; }}")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        barra = QHBoxLayout()
        info = QLabel(
            f"{os.path.basename(caminho_imagem)}  —  "
            f"{self.pixmap_original.width()} × {self.pixmap_original.height()} px"
        )
        info.setStyleSheet(f"color: {t['text']}; font-weight: 600;")
        barra.addWidget(info)
        barra.addStretch()

        for texto, fn in [
            ("Ajustar", self._ajustar),
            ("100%", self._zoom_real),
            ("−", lambda: self._aplicar_zoom(0.8)),
            ("+", lambda: self._aplicar_zoom(1.25)),
            ("Fechar", self.close),
        ]:
            btn = QPushButton(texto)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                f"QPushButton {{ background: {t['surface']}; color: {t['text']}; "
                f"border: 1px solid {t['border']}; border-radius: 6px; padding: 6px 12px; }}"
                f"QPushButton:hover {{ background: {t['surface_hover']}; }}"
            )
            btn.clicked.connect(fn)
            barra.addWidget(btn)
        layout.addLayout(barra)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(False)
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll.setStyleSheet(f"QScrollArea {{ border: 1px solid {t['border']}; background: {t['bg']}; }}")

        self.lbl_img = QLabel()
        self.lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll.setWidget(self.lbl_img)
        layout.addWidget(self.scroll, 1)

        self._renderizar()

    def _ajustar(self) -> None:
        self.ajustar_tela = True
        self._renderizar()

    def _zoom_real(self) -> None:
        self.ajustar_tela = False
        self.escala = 1.0
        self._renderizar()

    def _aplicar_zoom(self, fator: float) -> None:
        if self.ajustar_tela:
            avail = self.scroll.viewport().size()
            if self.pixmap_original.width() > 0 and self.pixmap_original.height() > 0:
                self.escala = min(
                    avail.width() / self.pixmap_original.width(),
                    avail.height() / self.pixmap_original.height(),
                )
            self.ajustar_tela = False
        self.escala = max(0.15, min(5.0, self.escala * fator))
        self._renderizar()

    def _renderizar(self) -> None:
        if self.pixmap_original.isNull():
            return
        if self.ajustar_tela:
            avail = self.scroll.viewport().size()
            alvo = QSize(max(avail.width() - 16, 200), max(avail.height() - 16, 200))
            pix = self.pixmap_original.scaled(
                alvo, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
        else:
            w = max(1, int(self.pixmap_original.width() * self.escala))
            h = max(1, int(self.pixmap_original.height() * self.escala))
            pix = self.pixmap_original.scaled(
                w, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
        self.lbl_img.setPixmap(pix)
        self.lbl_img.resize(pix.size())

    def resizeEvent(self, event) -> None:
        """Reajusta a visualização proporcionalmente ao redimensionar a janela."""
        super().resizeEvent(event)
        if self.ajustar_tela:
            self._renderizar()

    def wheelEvent(self, event) -> None:
        """Aplica zoom incremental com a roda do mouse."""
        if event.angleDelta().y() > 0:
            self._aplicar_zoom(1.15)
        else:
            self._aplicar_zoom(0.87)


class AreaImagemCarregada(QWidget):
    """Área interativa de preview que adapta sua moldura à proporção real da imagem."""

    clicou_para_carregar = Signal()

    def __init__(self, parent=None) -> None:
        """Inicializa o container vazio aguardando carregamento ou colagem de imagem.

        Args:
            parent: Widget pai opcional.
        """
        super().__init__(parent)
        self.pixmap_original: QPixmap | None = None
        self.tema_atual = obter_paleta(True)

        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(220)

        self.layout_raiz = QVBoxLayout(self)
        self.layout_raiz.setContentsMargins(0, 0, 0, 0)
        self.layout_raiz.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.moldura = QFrame()
        self.moldura.setCursor(Qt.CursorShape.PointingHandCursor)
        self.moldura.mousePressEvent = lambda e: self.clicou_para_carregar.emit()

        layout_m = QVBoxLayout(self.moldura)
        layout_m.setContentsMargins(4, 4, 4, 4)
        layout_m.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.lbl_conteudo = QLabel()
        self.lbl_conteudo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout_m.addWidget(self.lbl_conteudo)

        self.layout_raiz.addWidget(self.moldura)
        self._mostrar_vazio()

    def aplicar_tema(self, paleta: dict[str, str]) -> None:
        """Atualiza cores da moldura e texto de placeholder conforme o tema ativo.

        Args:
            paleta: Dicionário de cores do tema.
        """
        self.tema_atual = paleta
        self.moldura.setStyleSheet(
            f"QFrame {{ background-color: {paleta['surface']}; "
            f"border: 2px solid {paleta['border']}; border-radius: 10px; }}"
        )
        self.lbl_conteudo.setStyleSheet(
            f"QLabel {{ background: transparent; border: none; color: {paleta['text_muted']}; font-size: 14px; }}"
        )

    def _mostrar_vazio(self) -> None:
        self.pixmap_original = None
        self.lbl_conteudo.setMinimumSize(0, 0)
        self.lbl_conteudo.setMaximumSize(16777215, 16777215)
        self.lbl_conteudo.setWordWrap(True)
        self.lbl_conteudo.setPixmap(QPixmap())
        self.lbl_conteudo.setText(
            "Nenhuma imagem carregada\n\n"
            "Clique em \"Carregar Imagem\", clique aqui ou pressione Ctrl+V para colar um print\n"
            f"Limites: {CENA_MIN_W}×{CENA_MIN_H}px até {CENA_MAX_W}×{CENA_MAX_H}px (máx. {CENA_MAX_MB} MB)"
        )
        self._atualizar_geometria()

    def definir_imagem(self, caminho: str) -> None:
        """Exibe uma imagem na área de preview mantendo sua proporção original.

        Args:
            caminho: Caminho do arquivo de imagem validado.
        """
        pix = QPixmap(caminho)
        if pix.isNull():
            self._mostrar_vazio()
            return
        self.pixmap_original = pix
        self.lbl_conteudo.setWordWrap(False)
        self.lbl_conteudo.setText("")
        self._atualizar_geometria()

    def _atualizar_geometria(self) -> None:
        avail_w = max(self.width() - 8, 220)
        avail_h = max(self.height() - 8, 180)

        if self.pixmap_original is None or self.pixmap_original.isNull():
            self.moldura.setFixedSize(avail_w, avail_h)
            return

        img_w = self.pixmap_original.width()
        img_h = self.pixmap_original.height()
        ratio = img_w / max(img_h, 1)

        max_inner_w = max(avail_w - 12, 120)
        max_inner_h = max(avail_h - 12, 120)

        if max_inner_w / max(max_inner_h, 1) > ratio:
            alvo_h = max_inner_h
            alvo_w = max(1, int(round(alvo_h * ratio)))
        else:
            alvo_w = max_inner_w
            alvo_h = max(1, int(round(alvo_w / ratio)))

        pix_redim = self.pixmap_original.scaled(
            alvo_w, alvo_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.lbl_conteudo.setFixedSize(pix_redim.size())
        self.lbl_conteudo.setPixmap(pix_redim)
        self.moldura.setFixedSize(pix_redim.width() + 12, pix_redim.height() + 12)

    def resizeEvent(self, event) -> None:
        """Recalcula as dimensões do preview quando o layout muda de tamanho."""
        super().resizeEvent(event)
        self._atualizar_geometria()


class CardPaisResultado(QFrame):
    """Card compacto exibindo bandeira, nome e probabilidade de um país previsto."""

    CARD_W = 186
    CARD_H = 128

    def __init__(
        self,
        previsao: PrevisaoPais | None = None,
        destaque: bool = False,
        parent=None,
    ) -> None:
        """Inicializa um card preenchido com `PrevisaoPais` ou vazio como placeholder.

        Args:
            previsao: Objeto `PrevisaoPais` ou None para card placeholder.
            destaque: Aplica borda de destaque quando True (usado no Top 1).
            parent: Widget pai opcional.
        """
        super().__init__(parent)
        self.previsao = previsao
        self.destaque = destaque
        self.paleta = obter_paleta(True)

        self.setFixedSize(self.CARD_W, self.CARD_H)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(5)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.lbl_bandeira = QLabel()
        self.lbl_bandeira.setFixedSize(88, 55)
        self.lbl_bandeira.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.lbl_bandeira, alignment=Qt.AlignmentFlag.AlignCenter)

        self.lbl_nome = QLabel()
        self.lbl_nome.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_nome.setWordWrap(False)
        layout.addWidget(self.lbl_nome)

        self.barra = QProgressBar()
        self.barra.setRange(0, 1000)
        self.barra.setTextVisible(False)
        self.barra.setFixedHeight(6)
        layout.addWidget(self.barra)

        self.lbl_pct = QLabel()
        self.lbl_pct.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.lbl_pct)

        if previsao is not None:
            caminho_band = os.path.join(PASTA_BANDEIRAS, f"{slug_pais(previsao.pais)}.png")
            if os.path.exists(caminho_band):
                pix = QPixmap(caminho_band).scaled(
                    88, 55, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
                self.lbl_bandeira.setPixmap(pix)

            nome_curto = previsao.pais if len(previsao.pais) <= 21 else previsao.pais[:19] + "…"
            self.lbl_nome.setText(nome_curto)
            self.lbl_nome.setToolTip(previsao.pais)
            self.barra.setValue(int(round(previsao.confianca_pct * 10)))
            self.lbl_pct.setText(f"{previsao.confianca_pct:.1f}%")
        else:
            self.lbl_bandeira.hide()
            self.lbl_nome.hide()
            self.barra.hide()
            self.lbl_pct.hide()

        self._atualizar_estilo()

    def aplicar_tema(self, paleta: dict[str, str]) -> None:
        """Aplica nova paleta de cores ao card e seus subelementos.

        Args:
            paleta: Dicionário de cores do tema ativo.
        """
        self.paleta = paleta
        self._atualizar_estilo()

    def _atualizar_estilo(self) -> None:
        p = self.paleta
        borda = f"2px solid {p['accent']}" if self.destaque else f"1px solid {p['border']}"
        self.setStyleSheet(
            f"CardPaisResultado {{ background-color: {p['surface']}; border: {borda}; border-radius: 10px; }}"
        )
        self.lbl_bandeira.setStyleSheet("QLabel { background: transparent; border: none; }")
        self.lbl_nome.setStyleSheet(
            f"QLabel {{ background: transparent; border: none; color: {p['text']}; font-size: 12px; font-weight: 700; }}"
        )
        self.lbl_pct.setStyleSheet(
            f"QLabel {{ background: transparent; border: none; color: {p['text_muted']}; font-size: 12px; font-weight: 600; }}"
        )
        self.barra.setStyleSheet(
            f"QProgressBar {{ background-color: {p['bg']}; border: none; border-radius: 3px; }}"
            f"QProgressBar::chunk {{ background-color: {p['accent']}; border-radius: 3px; }}"
        )


class CardMetaResultado(QFrame):
    """Card horizontal exibindo um meta correspondente encontrado na imagem."""

    def __init__(self, meta: MetaRanqueada, parent=None) -> None:
        """Constrói o card com miniatura opcional, país, categoria, relevância e descrição.

        Args:
            meta: Instância de `MetaRanqueada` retornada pelo `MotorGeoMeta`.
            parent: Widget pai opcional.
        """
        super().__init__(parent)
        self.meta = meta
        self.paleta = obter_paleta(True)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(10)

        self.lbl_thumb: QLabel | None = None
        if meta.imagem_local and os.path.exists(meta.imagem_local):
            pix = QPixmap(meta.imagem_local)
            if not pix.isNull():
                self.lbl_thumb = QLabel()
                self.lbl_thumb.setFixedSize(100, 64)
                self.lbl_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self.lbl_thumb.setPixmap(
                    pix.scaled(100, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                )
                layout.addWidget(self.lbl_thumb, alignment=Qt.AlignmentFlag.AlignTop)

        corpo = QVBoxLayout()
        corpo.setContentsMargins(0, 0, 0, 0)
        corpo.setSpacing(3)

        cabecalho = f"#{meta.rank}  {meta.pais_normalizado}  •  {meta.categoria}  •  {meta.relevancia_pct:.1f}%"
        self.lbl_cabecalho = QLabel(cabecalho)
        corpo.addWidget(self.lbl_cabecalho)

        self.lbl_titulo: QLabel | None = None
        if meta.titulo:
            self.lbl_titulo = QLabel(meta.titulo)
            self.lbl_titulo.setWordWrap(True)
            corpo.addWidget(self.lbl_titulo)

        self.lbl_desc = QLabel(meta.descricao)
        self.lbl_desc.setWordWrap(True)
        corpo.addWidget(self.lbl_desc)

        layout.addLayout(corpo, 1)
        self._atualizar_estilo()

    def aplicar_tema(self, paleta: dict[str, str]) -> None:
        """Atualiza cores do card conforme o tema ativo.

        Args:
            paleta: Dicionário de cores do tema.
        """
        self.paleta = paleta
        self._atualizar_estilo()

    def _atualizar_estilo(self) -> None:
        p = self.paleta
        self.setStyleSheet(
            f"CardMetaResultado {{ background-color: {p['surface']}; "
            f"border: 1px solid {p['border']}; border-radius: 8px; }}"
        )
        if self.lbl_thumb is not None:
            self.lbl_thumb.setStyleSheet(
                f"QLabel {{ background-color: {p['bg']}; border: 1px solid {p['border']}; border-radius: 6px; }}"
            )
        self.lbl_cabecalho.setStyleSheet(
            f"QLabel {{ background: transparent; border: none; color: {p['accent']}; font-size: 12px; font-weight: 700; }}"
        )
        if self.lbl_titulo is not None:
            self.lbl_titulo.setStyleSheet(
                f"QLabel {{ background: transparent; border: none; color: {p['text']}; font-size: 13px; font-weight: 600; }}"
            )
        self.lbl_desc.setStyleSheet(
            f"QLabel {{ background: transparent; border: none; color: {p['text']}; font-size: 12px; }}"
        )


class BotaoTemaToggle(QPushButton):
    """Botão deslizante customizado para alternar entre tema escuro e claro."""

    def __init__(self, parent=None) -> None:
        """Inicializa o toggle marcado como tema escuro ativo por padrão.

        Args:
            parent: Widget pai opcional.
        """
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(42)

    def paintEvent(self, event) -> None:
        """Desenha o rótulo e o interruptor deslizante conforme o estado atual."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        escuro = self.isChecked()
        p = obter_paleta(escuro)

        rect = self.rect().adjusted(2, 2, -2, -2)
        bg_color = QColor(p["surface_hover"] if self.underMouse() else "transparent")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg_color)
        painter.drawRoundedRect(rect, 10, 10)

        painter.setPen(QColor(p["text"]))
        font = QFont(self.font())
        font.setPointSize(10)
        painter.setFont(font)
        texto = "Tema Escuro" if escuro else "Tema Claro"
        painter.drawText(
            rect.adjusted(14, 0, -56, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            texto,
        )

        sw_w, sw_h = 38, 20
        sw_x = rect.right() - sw_w - 10
        sw_y = rect.center().y() - sw_h // 2

        track_color = QColor("#3b82f6") if escuro else QColor("#9ca3af")
        painter.setBrush(track_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(sw_x, sw_y, sw_w, sw_h, sw_h / 2, sw_h / 2)

        knob_d = 14
        knob_x = sw_x + sw_w - knob_d - 3 if escuro else sw_x + 3
        knob_y = sw_y + 3
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(knob_x, knob_y, knob_d, knob_d)
        painter.end()


class BotaoMicroestadosToggle(QPushButton):
    """Botão deslizante ON/OFF para ligar/desligar a priorização de microestados e ilhas raras."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(False)  # OFF por padrão: reduz falsos positivos em mapas normais
        self._tema_escuro = True
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(42)
        self.setToolTip(
            "ON: mantém peso total para microestados e ilhas raras (ideal para mapas comunitários).\n"
            "OFF: reduz falsos positivos de microestados/ilhas raras (ideal para mapas padrão)."
        )

    def definir_tema_escuro(self, escuro: bool) -> None:
        self._tema_escuro = bool(escuro)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        ativo = self.isChecked()
        p = obter_paleta(self._tema_escuro)

        rect = self.rect().adjusted(2, 2, -2, -2)
        bg_color = QColor(p["surface_hover"] if self.underMouse() else "transparent")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg_color)
        painter.drawRoundedRect(rect, 10, 10)

        painter.setPen(QColor(p["text"]))
        font = QFont(self.font())
        font.setPointSize(10)
        painter.setFont(font)
        painter.drawText(
            rect.adjusted(14, 0, -56, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            "Microestados",
        )

        sw_w, sw_h = 38, 20
        sw_x = rect.right() - sw_w - 10
        sw_y = rect.center().y() - sw_h // 2

        track_color = QColor("#3b82f6") if ativo else QColor("#9ca3af")
        painter.setBrush(track_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(sw_x, sw_y, sw_w, sw_h, sw_h / 2, sw_h / 2)

        knob_d = 14
        knob_x = sw_x + sw_w - knob_d - 3 if ativo else sw_x + 3
        knob_y = sw_y + 3
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(knob_x, knob_y, knob_d, knob_d)
        painter.end()
