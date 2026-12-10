"""Interpretación geométrica de detecciones y lectura Braille Unicode.

No se asume idioma en el dataset Angelina: las etiquetas son patrones de puntos 1..63.
Los espacios NO están anotados: se infieren heurísticamente de las distancias.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
from statistics import median


@dataclass(frozen=True)
class Cell:
    x1: float
    y1: float
    x2: float
    y2: float
    pattern: int  # 1..63; coincide con máscara Unicode Braille
    confidence: float = 1.0

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


def char_from_pattern(pattern: int) -> str:
    if not 1 <= int(pattern) <= 63:
        raise ValueError(f"Patrón inválido {pattern}; esperado 1..63")
    return chr(0x2800 + int(pattern))


def rows_from_cells(cells: Sequence[Cell], row_tolerance: float = 0.70) -> list[list[Cell]]:
    """Ordena por filas basadas en coordenada central vertical y altura mediana."""
    if not cells:
        return []
    sizes = [c.height for c in cells if c.height > 0]
    tolerance = max(1.0, median(sizes) * row_tolerance) if sizes else 1.0
    groups: list[list[Cell]] = []
    for c in sorted(cells, key=lambda v: (v.cy, v.cx)):
        candidates = [i for i, group in enumerate(groups)
                      if abs(c.cy - median([v.cy for v in group])) <= tolerance]
        if candidates:
            nearest = min(candidates, key=lambda i: abs(c.cy - median([v.cy for v in groups[i]])))
            groups[nearest].append(c)
        else:
            groups.append([c])
    groups.sort(key=lambda group: median(v.cy for v in group))
    return [sorted(group, key=lambda v: v.cx) for group in groups]


def reconstruct_unicode(cells: Sequence[Cell], gap_factor: float = 1.65) -> str:
    """Obtiene secuencia Unicode con saltos de línea/espacios inferidos geométricamente.

    La separación del braille real exige estimación del paso de celda: se utiliza
    mediana de diferencias próximas, con mínimo relativo al ancho del cuadro.
    """
    lines: list[str] = []
    for row in rows_from_cells(cells):
        if not row:
            continue
        widths = [v.width for v in row if v.width > 0]
        median_width = median(widths) if widths else 1.0
        diffs = [row[i].cx - row[i-1].cx for i in range(1, len(row))]
        candidate_pitch = [d for d in diffs if median_width * .7 <= d <= median_width * 2.0]
        pitch = median(candidate_pitch) if candidate_pitch else median_width * 1.2
        threshold = max(gap_factor * pitch, 1.7 * median_width)
        out = [char_from_pattern(row[0].pattern)]
        for prev, cur in zip(row, row[1:]):
            delta = cur.cx - prev.cx
            # Sólo añadimos espacios cuando existe un intervalo claramente superior al paso habitual.
            if delta > threshold:
                inferred = 1  # el número exacto de celdas vacías no se conoce desde el CSV
                out.append(" " * inferred)
            out.append(char_from_pattern(cur.pattern))
        lines.append("".join(out))
    return "\n".join(lines)


def spanish_grade1_basic(braille_text: str) -> str:
    """Decodificación básica aproximada del braille español grado 1, NO completa.

    Para signografía avanzada, contracciones, matemáticas o documentos reales,
    usar Liblouis y las tablas oficiales de la ONCE. Retiene símbolos no mapeados
    como Unicode braille; evita falsificar transliteraciones.
    """
    letters = {"a":"1","b":"12","c":"14","d":"145","e":"15","f":"124",
               "g":"1245","h":"125","i":"24","j":"245","k":"13","l":"123",
               "m":"134","n":"1345","o":"135","p":"1234","q":"12345","r":"1235",
               "s":"234","t":"2345","u":"136","v":"1236","w":"2456","x":"1346",
               "y":"13456","z":"1356"}
    def dots_to_mask(s: str) -> int:
        return sum(1 << (int(d)-1) for d in s)
    glyph_to_letter = {chr(0x2800 + dots_to_mask(dots)):letter for letter,dots in letters.items()}
    # Nótese que Braille también puede usar esos puntos para otras funciones, según contexto.
    extras = {"12356":"á", "2346":"é", "34":"í", "346":"ó", "23456":"ú",
              "12456":"ñ", "1256":"ü"}
    glyph_to_letter.update({chr(0x2800 + dots_to_mask(d)):ch for d,ch in extras.items()})
    capital = chr(0x2800 + dots_to_mask("46"))
    number = chr(0x2800 + dots_to_mask("3456"))
    numkeys = "abcdefghij"
    out: list[str] = []
    uppercase = False
    number_mode = False
    for glyph in braille_text:
        if glyph == capital:
            uppercase = True
            continue
        if glyph == number:
            number_mode = True
            continue
        if glyph.isspace():
            out.append(glyph)
            uppercase = False
            number_mode = False
            continue
        letter = glyph_to_letter.get(glyph, glyph)
        if number_mode and letter in numkeys:
            letter = str((numkeys.index(letter)+1)%10)
        else:
            number_mode = False
        if uppercase:
            letter = letter.upper()
            uppercase = False
        out.append(letter)
    return "".join(out)
