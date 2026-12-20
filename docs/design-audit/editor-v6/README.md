# Editor v6.1 (PO 19 dic 2026) — formato CutAI

Referencia: capturas y 2 grabaciones de CutAI de la PO (no en el repo). Figma página «📱 Diseño nuevo · 2 dic»:
3308:123 A barra principal · 3308:224 B video seleccionado · 3308:325 C audio · 3308:414 D foto encima ·
3308:513 E Adjust · 3308:600 F Cover. 3306:123/219 = «YA NO SE USA».

| Qué | Código |
|---|---|
| ‹ / nombre / Export / 1080p junto al video (409 pt) | EditorV4View.header, previewTop/previewMax |
| Barras por selección, Delete fijo rojo | ToolMenu.selected, SelectedRow, ToolbarV4 |
| Línea fija al centro, pistas se deslizan, nombres antes del 0:00 | EditorV4Timeline (scrub, videoRowHeader, rowIcons) |
| Adjust | EditorV6Adjust.swift (draft color_adjust) |
| Extract | EditorV6Extract.swift (m4a en el iPhone → fila de sonidos, video 0 %) |
| Cover | EditorV6Cover.swift (CoverStore en el iPhone; primer cuadro al exportar) |

Diferencias conocidas con Figma: los íconos del app son SF Symbols (Figma usa trazos propios parecidos).
Pendiente: Crop/Resize (9:16, 16:9, 1:1, 4:3, girar) de fotos encima; duración «2.5s» en cada foto de la pista.
