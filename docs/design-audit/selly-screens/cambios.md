# Selly · pantallas nuevas + regla de precio de TikTok (12 dic 2026)

Figma (archivo rXfUuJQgwZIZJTuONvU1Z7, página "📱 Diseño nuevo · 2 dic"):
- **3246:121** "Selly · pantallas nuevas v2 (regla de precio TikTok) · APROBADO 12 dic" (PO "si").
- 3244:121 (la primera versión) marcada **YA NO SE USA** (no se borró).

## Qué cambió en Figma (v2)
- 1 · Búsqueda: un solo resultado (sin "otro resultado", para que no parezca comparación), sin estrellas ni precio.
- 4 · Producto: foto de SU producto, nombre y botón «Lo quiero» (ancho completo). Sin estrellas ni precio.
- 7 · Precio (nuevo): solo si ella dice el precio; siempre con «el precio puede variar» debajo.

## Regla de precio (servidor, `cutsell_worker/motion_graphics.apply_price_rule`)
- Un precio (price, old_price, un contador con $, una oferta con número) sale SOLO si ese número está en lo que
  ella dice en el video (19.99 = "19,99" = "$19.99"; un número dicho en palabras no cuenta, por seguridad).
- Si sale, se agrega la línea «el precio puede variar» / «price may vary» (según su idioma).
- Precio tachado, "antes/ahora" u oferta: solo si ella lo dijo. Si no, la gráfica se rechaza y Selly lo dice.
- Vale para Selly (Match), el Auto-anuncio y lo que ella cambia a mano en el editor de gráficas.
- La llamada a comprar del Auto-anuncio ya NO usa el precio escrito del producto (puede no coincidir con el checkout).

## Pantallas (servidor, plantillas nuevas)
`search`, `notification`, `message`, `product` (necesita una foto suya: media_id), `cart_list`, `review`
(estrellas solo si ella las dice). Medidas copiadas de Figma en puntos y escaladas a 720 px (×720/390), fuente
Plus Jakarta Sans (los mismos archivos del iPhone, licencia OFL). Íconos dibujados (SVG), sin emojis.
Se dibujan en el servidor como las otras gráficas; el iPhone las reproduce como capa y se editan en el panel de
gráficas. Lugar por defecto: el centro de cada tarjeta en Figma.

## Pruebas
tests/test_cutsell_motion_graphics.py: regla de precio (números, idioma, oferta, contador), pantallas sin precio,
producto pide foto suya, las 7 se dibujan dentro del cuadro (navegador real). NO desplegado: espera OK.

## 12 dic (tarde): como Figma también en el video (PO "si")
- La PO preguntó si el video se ve como el diseño: no del todo (la tarjeta salía ENCIMA de su video). Ahora, mientras
  sale una pantalla o el precio, su video baja a 393/693 del alto (como en Figma) y la tarjeta queda arriba; al
  final vuelve suave (el mismo movimiento de las tarjetas "split" del Auto-anuncio). El movimiento es parte de la
  gráfica: cambiarla o quitarla lo cambia o lo quita; si no se puede dibujar, tampoco se mueve el video.
- Precio = diseño de la tarjeta 7 (pastilla azul recta + «el precio puede variar»). Si ella dijo un precio anterior
  (tachado) o hay etiqueta, se usa el diseño viejo de precio (Figma no tiene esa variante).
- Diferencia chica: arriba queda negro (#000) y en Figma es azul muy oscuro (#0B0D1A).
