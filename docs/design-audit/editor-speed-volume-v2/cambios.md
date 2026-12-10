# Editor · Speed y Volume v2 (10 dic 2026)

Pedido de la PO: Speed solo cambiaba el corte seleccionado; Volume igual. Deben tener las dos opciones: esta parte o todo el video. Además, al tocar otro corte con la fila de Audio abierta, la fila saltaba a Edit.

- Figma (página "📱 App build 78 · 03 Edits, Editor y Export"):
  - 28b · Speed v2 (3230:648), aprobado 10 dic.
  - 27b · Volume v2 (3230:708), aprobado 10 dic. Los botones reemplazan el texto "Toca una parte del video…".
  - Viejos marcados "YA NO SE USA": 28 · Speed (3017:1148), 27 · Volume + Clean up (3017:1089).
- Código: `ScopeChoiceV5` en EditorV5Panels.swift (mismo estilo que los botones de velocidad), `wholeScope` en EditorV4View.swift, `setWholeVideoSpeed` en EditorV5Model.swift.
- Reglas: con un corte seleccionado empieza en "This part"; sin nada seleccionado, "Whole video"; "This part" sin selección selecciona el corte bajo el cursor.
