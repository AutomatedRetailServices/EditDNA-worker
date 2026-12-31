# Bitácora de builds de CutSell (iOS / TestFlight)

Este archivo es el registro permanente de cada versión de la app de iPhone de CutSell que se mandó a TestFlight. El número de build es el mismo número que muestra TestFlight. El más nuevo va primero (el más nuevo arriba, 1 abajo). Las fechas y horas están en hora del Este (ET), y son el momento en que corrió la subida a TestFlight. Cuando dice "commit" quiere decir "versión guardada del código": el "commit de la app" es el código que se armó para ese build, y el "commit del pedido a TestFlight" es una versión chiquita que a veces se guarda solo para pedir la subida (en ese caso aparece aparte). La "rama" es la línea de trabajo de donde salió ese código, según el historial de git.

Regla: después de CADA build nuevo, agregar su entrada al inicio de este archivo, en el mismo commit del build. Si el build cambia pantallas, actualizar también docs/design-audit/.






## Rama · ícono nuevo de la app: carrito con video (26 nov, en el build 109)

- PO: "vamos a cambiar el icono del app en apple store y en testflight" (carrito con video y etiqueta $), 90 % del
  ancho, centrado; final elegido: **fondo blanco, brillo morado suave detrás (luz, sin sombra gris), pantalla azul**
  ("coloca esto… para el testflight, cámbialo con el que tenemos actual"). AppIcon-1024.png 1024×1024 RGB sin
  transparencia; el hueco del aro deja ver el fondo; los puntos de la cinta en blanco. Se probaron y descartaron:
  lavanda, fondo oscuro (morado y colores .ai), luz girando de colores y la pantalla repintada con los colores del
  .ai (se veía "pintada con brocha": habría que generar la imagen de nuevo). Figma: frame "Ícono de la app" con nota
  (Figma no recibe imágenes desde aquí).

## Rama · la línea arrastrada lleva las pistas; sin saltos de bloque (21 nov, en el build 108)

- PO (build 107): "el time line no se mueve al compás cuando lo quiero llevar yo… cuando termina es como que se mueve de
  bloque" y "llego al tope de la pantalla, arrastro la línea y si no está en play el time line no se mueve".
- Ahora (`7eda9648`): en play la línea camina hasta la mitad y desde ahí las pistas se corren suave cuadro a cuadro
  (sin pasar de página); al final la línea sigue hasta el final del corte. Arrastrando la línea, cerca de un borde
  (44 pt) las pistas se corren solas (aunque el dedo esté quieto), más rápido mientras más pegado al borde.
- Probado con dedo de prueba en el simulador (run `44960102712`): línea llevada al borde derecho 3 s → pistas de 0 a
  28.1 s, línea a 38.0 s (el final); de vuelta al borde izquierdo → pistas a 0. 147 pruebas de la app, 0 fallas.

## Rama · las hojas de abajo se cierran al bajarlas (21 nov, en el build 107)

- PO: "ese slide up no baja cuando tratas de bajarlo". La hoja (WISheetCard) no tenía gesto. Ahora jalar hacia abajo
  desde arriba (la barrita gris y el título) la cierra: más de 110 pt, o un jalón rápido; un jalón corto vuelve a su
  sitio. En "What are you promoting?" y en "Video too long".
- Probado con un dedo de prueba en el simulador (ShopDesignUITests.testPromotingSheetPullsDownToClose, run
  `44951264262`): PASS se cierra al jalar, PASS un jalón corto no la cierra. En la misma corrida, la prueba vieja del
  Shop board marca 2 FAIL de búsqueda (el "seleccionado" de Tall y el ID del menú de mantener; el botón Duplicate del
  menú sí aparece): es el problema conocido de los IDs tapados por el padre, no un cambio de esta rama.
- 145 pruebas de la app, 0 fallas (3 nuevas: SheetPullTests).

## Rama · "What are you promoting?": opción A, un toque (21 nov, en el build 107)

- PO: "¿cómo podemos rediseñar este paso más cómodo, más práctico?" → elegida la **A** (Figma `3094:357`; la B
  `3094:421` queda como referencia; la hoja vieja `3014:413` sin tocar).
- Antes: 3 toques (marca → producto → Continue), una marca de 1 producto igual había que abrirla, y al abrir la última
  marca su producto quedaba escondido abajo. Ahora (`69233691`): una lista plana (producto en grande + marca abajo), lo
  último usado primero con la etiqueta "Last used"; un toque elige y sigue (sin Continue); marcas como chips para
  filtrar; "+ New brand or product" (con un chip puesto, ya trae la marca); "Mixed products? Detect for me" igual.
- 142 pruebas de la app, 0 fallas (3 nuevas: PromotingOrderTests). Captura `promoting_sheet` igual a Figma.
  Nota: la prueba de UI vieja Build24UITests usa el botón Continue, que ya no existe (no corre en el CI).

## Rama · editor: la línea de reproducción se mueve sola y se arrastra (21 nov, en el build 107)

- PO: "la línea negra que se mueve en play… debe moverse independiente… y que con el dedo se pueda desplazar; ahora
  mismo no permite". Antes (21 oct, estilo CapCut) la línea estaba quieta en el medio y las pistas pasaban debajo.
- Ahora (Figma 14d `3092:648`, `5d972e17`): en play la línea avanza sobre las pistas; las pistas pasan de página solo
  cuando llega al 85 % del ancho. Con el dedo en la línea (±24 pt) o en la regla de tiempos se lleva a cualquier punto;
  arrastrar en otro lugar corre las pistas sin cambiar el tiempo; arriba/abajo sigue moviendo las filas; con dos dedos
  el zoom deja la línea en su sitio. Agarradera pequeña sobre la regla.
- 139 pruebas de la app, 0 fallas (6 nuevas: TimelineViewportTests). Captura del simulador revisada.
- Costo (PO "analiza el precio de costo de ese video del broll"): estimado ~US$0.03 por video (corte Sonnet 2-3 ¢
  medido en 54 s + B-roll Haiku < 0.5 ¢ según la tabla del código, sin Modal ni R2). 200 videos ≈ US$6-10. El costo
  exacto por video no se registra hoy: propuesta de una línea de costo en el registro del servidor, pendiente del OK.

## Rama · línea de tiempo: fotos y videos encima se ven tal como son (20 nov, en el build 106)

- PO: "el video del b-roll en el editor se queda como un video1 en toda una línea azul… todo lo que se overlay en foto o
  video debe presentarse tal como es". Causa: el diseño viejo (Figma 04_Editor 9, "White Indigo") tapaba los cuadros
  con una barra azul con el nombre. Ahora (Figma 14c `3090:733`, `932671ad`): se ve la imagen real (fotos) o los cuadros
  del video, y el nombre va en una etiqueta oscura pequeña arriba a la izquierda; seleccionado = borde azul de 2.
- Captura del simulador `editor_v4_video_overlay` igual a Figma 14c. 133 pruebas de la app, 0 fallas.

## Rama · editor: el B-roll se veía lento (20 nov, en el build 105)

- PO (después del build 104): "el error sigue en play… el broll… es lento el video". Causa: en el editor un video
  encima (B-roll) se dibujaba con fotos sueltas, máximo 5 por segundo, sacadas una a una del video grande del servidor.
  Arreglo (`49d436c9`): se reproduce como video de verdad, sin sonido propio (el sonido sigue en la mezcla del
  editor), al mismo tiempo que el corte; usa primero la copia que este iPhone subió. 133 pruebas de la app, 0 fallas
  (4 nuevas: OverlayVideoSyncTests).

## Rama · cámara + B-roll: el video no aparecía (20 nov, en el build 104)

- PO (proyecto "Cut Nov 20"): "usando la cámara y usando b-roll no funciona. nunca agregó el broll… el video que se graba
  desde la cámara del app no se guarda en el teléfono en automático".
- Lo que encontré: la marca de B-roll SÍ llegó al motor (`flowb_submit … clip_types=primary,broll broll_kinds=video`,
  17:16 UTC) y el corte SÍ tiene el B-roll ("Video 1" en la línea de overlays). Pero el corte se hace con el audio antes
  de que terminen de subir los videos; el servidor preguntó "¿está el video?" mientras subía, recibió "no" y lo recordó
  10 minutos. El editor lo marcó como borrado y pidió restaurarlo; la restauración falló porque los clips de la cámara
  no estaban en Fotos ("This video's original isn't in Photos anymore").
- Servidor (`9e52489`, DEPLOY con OK de la PO 14:22 ET; Render `dep-dc09s1rl550s73884ckg` en vivo 14:23): "no está" se recuerda solo 20 s; "está" sigue
  10 min. 1342 pruebas del servidor, 0 fallas (1 nueva).
- App (`47dbce15`): cada clip grabado con la cámara de CutSell (con voz o B-roll) se guarda también en Fotos y queda
  como el original del corte (la restauración funciona). Texto del permiso de Fotos actualizado (inglés y español).
  129 pruebas de la app, 0 fallas (2 nuevas: CameraOriginalsTests).

## Rama · cámara Mirror (20 nov, sin build todavía)

- PO: "el botón de mirror debería estar activado por default… la cámara en selfie mode está mirror activada, contrario a
  una cámara normal de iPhone". Ahora Mirror viene prendido: la selfie muestra la imagen real (las letras del producto se
  leen bien). Apagado = como la cámara del iPhone (espejo). El video se guarda siempre con la imagen real.
- 127 pruebas de la app, 0 fallas (1 nueva: CameraMirrorTests).

## Rama · editor: clips girados (19 nov, sin build todavía)

- PO (proyecto "Cut Nov 14"): en el editor algunos clips salían girados. Causa: la vista previa del editor usaba el giro
  del primer video para todos los clips; un video filmado en otra posición salía de lado. La exportación ya giraba
  cada clip con el suyo (ExportSegment.transform). Arreglo: cada clip con el giro de su propio video
  (PreviewOrientation). 126 pruebas de la app, 0 fallas.
- B-roll de ese proyecto: el trabajo del 14 nov ya no está en el servidor (la cola guarda poco tiempo); todos los clips
  entraron como clips con voz. Pendiente: saber si los clips de B-roll se marcaron como B-roll al subirlos.

## Rama · 19 nov tarde (después del build 101, sin build todavía)

- Papelera **debajo del board, afuera** (PO: "que se ponga fuera del recuadro… se puede borrar sin querer"): solo borra
  si sueltas debajo del borde de abajo del board, cerca del bote. Figma S4t-A/B movidos.
- **Add products = opción A** (PO: "solo from photos… me gusta la A", Figma S2-A 3086:268 / S2-A0 3086:335): una tarjeta
  "Add photos"; se quitó "From my products" y la línea de Shape it. Solo fotos (videos: pendiente de la PO).
- 123 pruebas de la app, 0 fallas; flujo real probado en el simulador; capturas iguales a Figma.

## Rama · arreglos del 19 nov (después del build 100, sin build todavía)

- PO: "no me deja mover seleccionar nada de ese menu (add)", "no sé qué dice ese menú y para qué es", "recicle bin como en
  IG", "en choose a style sigue el texto de + my idea · debe eliminarse".
- Causa: al tocar algo en Title & design el cambio pasaba detrás del menú y no se veía; lo agregado quedaba escondido.
- Arreglos: Add cierra el menú y lo nuevo queda en el board, elegido; Words/Layout/Letters muestran arriba el título
  del board en vivo (Figma T1b 3085:489); papelera tipo Instagram al arrastrar (Figma S4t-A/B 3085:417 / 3085:453);
  el menú de mantener presionado cabe en el board; Choose a style ya no dice "＋ My idea".
- Prueba en el simulador con el flujo real (ShopDesignUITests): Layout, Letters, Add, mover, mantener presionado,
  duplicar, soltar en la papelera y Cut funcionan. 122 pruebas de la app, 0 fallas.

## Rama · Title & design + Background › Cut (18 nov 2026, sin build todavía)

- Pedido por la PO con 20 ejemplos de boards de Instagram ("mira las letras… cómo se corta backgrounds… recuadros
  dentro del background"); diseño en Figma T1–T5 aprobado ("si").
- Antes: My idea apagado (costaba ~1.4 centavos por captura; PO: "NO nos interesa… sin costos") y se quitó el texto de
  "About 2 cents" de la app y de Figma.
- Hecho en la app: Title & design (Words · Layout · Letters · Add), Background › Cut, productos fuera del borde y Back.
  Todo se guarda con el board. Una sola forma de dibujar para la pantalla y la foto exportada.
- Pruebas: 122 pruebas de la app, 0 fallas (11 nuevas: letras, formas del título, recortes, cosas agregadas, guardar y
  abrir, español). Capturas del simulador comparadas con Figma (docs/design-audit/build-100/cambios.md).

## Decisiones pendientes para después

- **B-roll automático del motor (anotado el 11 nov 2026):** El B-roll automático del motor será un feature solo de los planes de pago más altos. Mientras estamos en pruebas queda activo para todos. Cuando existan los planes, se separa por cuenta (control en el servidor) y las cuentas sin el feature verán '+ B-roll' con candado PRO y podrán poner B-roll a mano en el editor.

- **Shape it apagado (16 nov 2026):** la PO decidió "trabajaremos sin shape it ahora mismo.. eso nos cuesta dinero". En la app se esconden el botón "✦ Shape it" y su texto de ayuda (`ShopShapeFeature.isOn = false`); la pantalla y el código quedan guardados. El servidor de Shape it nunca se publicó (rama `feature/shape-kie`, sin deploy). Prueba de kie.ai del 16 nov (14 fotos, ~US$0.49 + un intento que se pasó de tiempo): el único que sirve es Nano Banana 2 ($0.04/foto), y aun así cambia algunos detalles (pantalón). Tabla solo en el bucket privado: `private-qa/shape-compare/20261112/sheet-models.jpg`.

## Motor de B-roll (servidor, no es un build de la app)

- **19 nov 2026 18:32 ET · DEPLOY con OK de la PO ("ok")** — `feat/simple-engine-v1` → `b35caab9` (rama `feature/broll-trace`). Render `dep-dbvodlon74is739smcog` en vivo.
  - Una línea en el registro por cada video enviado: cuántos clips y la marca de cada uno (`clip_type`, `broll_kind`). Sin nombres, links ni datos de la usuaria. Para revisar la prueba de B-roll de la PO ("no hizo b-roll", proyecto "Cut Nov 14").

- **18 nov 2026 14:15 ET · DEPLOY con OK de la PO ("ok")** — `feat/simple-engine-v1` → `80a64109` (rama `feature/shop-idea`). API de Render (`dep-dbuvhup5efls73berus0`) en vivo; 9,424 pruebas del motor pasan.
  - Nuevo: `POST /v1/shop/idea` para "My idea" del Shop board. Ella sube la captura de un board que le gusta; Claude Sonnet 5.5 la mira una vez y devuelve un mapa exacto: colores del fondo, cada texto (palabras, lugar, color, tipo de letra) y el lugar de cada producto (qué tipo, tamaño, giro). El iPhone arma el board de ella con sus productos en esos lugares y lo guarda como estilo en el teléfono.
  - Nada se guarda en el servidor (ni la foto ni el mapa) y la foto no se escribe en los registros. Máximo 30 ideas por día por usuaria.
  - Prueba real (board de prueba con 4 fotos de producto del bucket privado): encontró los 4 productos (bottom, top, shoes, top) y los 3 textos (título serif, subtítulo, marca). Tardó 5.3 s y costó US$0.0135. Hoja de comparación solo en el bucket privado: `private-qa/shop-idea/20261118/idea-sheet.jpg`.

- **17 nov 2026 14:20 ET · DEPLOY con OK de la PO ("ok")** — `feat/simple-engine-v1` → `fb3226b2` (rama `feature/smart-zoom`). Worker de Modal (128 pruebas pasan; 9,420 pruebas del motor pasan) y API de Render (`dep-dbuaertbedkc73992leg`) en vivo.
  - Zoom inteligente: la IA (Sonnet, en la misma revisión de palabras, sin costo extra) marca cada zoom y su tipo: rápido, lento, abrir, de cerca (cara, piel, ojos, labios, pelo, manos, cuerpo), puntos de una lista (entra en uno, sale en el siguiente). Zooms micro suaves en tramos quietos (sin IA).
  - Claude Haiku 5.5 mira un cuadro por zoom (una sola llamada por video, ~US$0.001) y dice a dónde va: el producto, su cara, su brazo... Si falla: detector de cara de OpenCV; si no hay cara: al centro. `CUTSELL_ZOOM_VISION=0` lo apaga.
  - Suave (PO: "de golpe", "muy cortos"): máximo 0.4 de zoom por segundo al entrar y salir; llega justo en la palabra; se queda mientras ella habla de eso (1.5-4 s).
  - Arreglo encontrado: con muchos zooms el video no se armaba ("Argument list too long"); el filtro largo ahora va por archivo.
  - Prueba real (Yaskira 04, 54 s): ~2-3 centavos el video completo. Pruebas de zoom en esta rama: ~US$0.20 en total.

- **14 nov 2026 15:58 ET · DEPLOY con OK de la PO** — `feat/simple-engine-v1` → `7f1a97d8` (rama `feature/broll-sound`). Worker de Modal (128 pruebas pasan) y API de Render (`dep-dbscmas9v7es73cb96ig`) en vivo.
  - Sonido del B-roll (diseño Figma E4s 3060:354): el B-roll sigue en silencio por defecto; solo una toma de video con la bocina encendida en la app (`broll_sound: "1"`) conserva su sonido, debajo de la voz al 30 % (PO: "opción 1"). Las fotos nunca tienen sonido.
  - Arreglo encontrado al hacerlo: cuando un video encima conservaba su sonido, la mezcla bajaba la voz a la mitad (amix sin `normalize=0`). Ahora la voz queda a su nivel; prueba que lo mide.
- **14 nov 2026 14:49 ET · DEPLOY con OK de la PO** — `feat/simple-engine-v1` avanzada a `09409a52` (rama `feature/broll-after-stop-engine`). Worker de Modal desplegado por el workflow (128 pruebas pasan) y API de Render en vivo (deploy `dep-dbsbm0e1egvs73dd8gf0`). Antes estaba el servidor del 8 nov (`602b977d`).
  - Por qué: la PO grabó un video hablando + un clip de B-roll sin hablar y el corte fallaba. Registros del worker: (1) el corte empezaba antes de que terminara de subirse el B-roll → "archivo no encontrado" (404) en cada reintento, hasta el límite de reintentos; (2) ya subido, el servidor viejo trataba el B-roll como clip hablado → "no speech found" y paraba todo. El motor nuevo nunca corta el B-roll, lo pone encima de la voz y espera hasta 60 s a que termine de subirse.
- **11 nov 2026 · rama `feature/broll-after-stop-engine`, commit `09409a52`** — decisiones de la PO sobre el build 80, aplicadas con pruebas simuladas (55 pruebas de B-roll pasan; sin deploy):
  - Dos pedazos del mismo clip largo quedan separados al menos ~4 s (con cara u otra toma en medio). Si un segundo pedazo no cabe con esa separación, se deja fuera.
  - Con "Keep this order", los pedazos de un clip largo quedan en su lugar del orden, con la cara en medio: pedazo A → cara → pedazo B → la toma siguiente.
  - Si una toma todavía se está subiendo al empezar el corte, el corte espera hasta 60 s en total (para todas las tomas pendientes juntas, no 60 s cada una); si llega, la IA la mira normal; si no, se coloca sin que la IA la vea. Ajuste: `CUTSELL_BROLL_UPLOAD_WAIT_SEC` (60 por defecto).
  - Pendiente de confirmar: 60 s en total (recomendado) en lugar de 60 s por toma.

## Resumen

| Build | Fecha (ET) | Resultado | Rama | Commit | En una línea |
|---|---|---|---|---|---|
| 116 | 2026-11-27 09:05 | ✅ subido 09:37 (pedido `579e72da`) | feature/shop-board | `f2ddb316` | Ícono: carrito neón sobre blanco, inclinado hacia adelante (rapidez) |
| 115 | 2026-11-27 06:39 | ✅ subido 06:49 (pedido `61eed9aa`; Apple recibió el paquete, el paso de espera falló por red como en la 109) | feature/shop-board | `9229aa80` | Ícono: carrito neón sobre blanco, play más pequeño (68 %) |
| 114 | 2026-11-27 05:55 | ✅ subido 06:13 (pedido `9698e4e1`) | feature/shop-board | `ddcd4c0a` | Ícono: carrito neón sin la etiqueta $, 80 % |
| 113 | 2026-11-27 05:37 | ✅ subido 05:48 (pedido `d8c3fd86`) | feature/shop-board | `6c040e6b` | Ícono: carrito al 80 % |
| 112 | 2026-11-27 03:50 | ✅ subido 04:08 (pedido `bf62bb3a`) | feature/shop-board | `52912b52` | Ícono: carrito plateado más grande |
| 111 | 2026-11-26 21:32 | ✅ subido 21:46 (pedido `f7b6149e`) | feature/shop-board | `8bdecb1a` | Ícono sin etiqueta $; el número rojo se borra al abrir |
| 110 | 2026-11-26 20:24 | ✅ subido 20:37 (pedido `c8cf500d`) | feature/shop-board | `4854519e` | Ícono final: carrito plateado sobre negro con brillo |
| 109 | 2026-11-26 16:42 | ✅ subido 16:53 (pedido `0dd64d6b`; Apple confirmó la entrega por correo, el paso final de espera se cortó por red) | feature/shop-board | `ec1c848c` | Ícono nuevo: carrito con video (fondo blanco, brillo morado) |
| 108 | 2026-11-21 19:26 | ✅ subido 19:42 (pedido `f7ad7827`) | feature/shop-board | `4afdb0b9` | Línea arrastrada al borde lleva las pistas; en play sin saltos de bloque |
| 107 | 2026-11-21 16:37 | ✅ subido 16:52 (pedido `ba1ce25c`) | feature/shop-board | `cad63698` | Línea del editor se mueve y se arrastra; "What are you promoting?" un toque; hojas se cierran al bajarlas |
| 106 | 2026-11-21 09:20 | ✅ subido 09:35 (pedido `ab4d0e15`) | feature/shop-board | `026083bd` | Línea de tiempo: fotos y videos encima se ven tal como son (sin barra azul) |
| 105 | 2026-11-20 18:55 | ✅ subido 19:12 (pedido `85b7a287`) | feature/shop-board | `5cdeb1dd` | Editor: el B-roll se reproduce como video de verdad (antes lento) |
| 104 | 2026-11-20 14:25 | ✅ subido 14:39 (pedido `1bad6754`) | feature/shop-board | `e29f910a` | Cámara: clips guardados en Fotos; Mirror prendido por defecto |
| 103 | 2026-11-19 18:17 | ✅ subido 18:17 (pedido `74fb3a0d`) | feature/shop-board | `87f89f57` | Editor: cada clip con el giro de su propio video (clips girados en "Cut Nov 14") |
| 102 | 2026-11-19 17:14 | ✅ subido 17:14 (pedido `c2c61c08`) | feature/shop-board | `c5066c9b` | Papelera debajo del board (afuera); Add products opción A (solo fotos) |
| 101 | 2026-11-19 10:17 | ✅ subido 10:17 (pedido `6eed9c93`) | feature/shop-board | `34a6b83f` | Add deja lo nuevo en el board; título en vivo en el menú; papelera tipo IG; menú de mantener presionado cabe; sin "＋ My idea" |
| 100 | 2026-11-18 22:18 | ✅ subido 22:18 (pedido `133e4fd2`) | feature/shop-board | `fbbb837e` | Title & design (Layout, Letters, Add) + Background › Cut + productos fuera del borde; My idea apagado; sin "2 cents" |
| 99 | 2026-11-18 16:51 | ✅ subido 16:51 (pedido `e92d17e1`) | feature/shop-board | `0cb3b834` | Choose a style en carrusel (Collage, Wear it, sus estilos) + ＋ My idea |
| 98 | 2026-11-17 19:13 | ✅ subido 19:13 (pedido `bc4e282a`) | feature/shop-board | `f92efc93` | "Add another photo or item" + boards guardados desde Home + mismo límite de tamaño |
| 97 | 2026-11-17 16:16 | ✅ subido 16:16 (pedido `6baa8a27`) | feature/shop-board | `de036d94` | Sin Shape it + zoom inteligente (velocidad y punto del zoom del motor) |
| 94 | 2026-11-15 14:41 | ✅ subido | feature/shop-board | `94577d79` (pedido `48003e28`) | Wear it con video de fondo (hasta 12 s, con sonido) |
| 93 | 2026-11-14 16:56 | ✅ subido | feature/shop-board | `d3e8aaa3` (pedido `b9f18d7e`) | Wear it + quitar productos + YOUR BRAND editable + bocina del B-roll |
| 92 | 2026-11-14 16:00 | ✅ subido | feature/shop-board | `90532ee8` (pedido `38803bc9`) | Clon con cámara delantera + cortes fallidos se abren con Try again |
| 91 | 2026-11-14 14:45 | ✅ subido | feature/shop-board | `4a028623` (pedido `6e7c65c3`) | Arreglo: varias fotos a la vez se quedaban cargando para siempre |
| 90 | 2026-11-14 11:14 | ✅ subido | feature/shop-board | `56d2fd68` | Shop board: fotos que ya no se quedan cargando + de 1 a 12 productos |
| 89 | 2026-11-14 07:39 | ✅ subido | feature/shop-board | `861c91b7` | Your board: board grande, tarjetas en una línea, el título se mueve |
| 88 | 2026-11-13 13:41 | ✅ subido | feature/shop-board | `506020f1` | Shop board: mover/agrandar/girar con los dedos más fácil + fondo automático que sigue el color de los productos |
| 87 | 2026-11-13 08:29 | ✅ subido | feature/shop-board | `3c9ed3b9` | Arreglo: la pestaña Shop boards muestra la barra de abajo |
| 86 | 2026-11-12 23:50 | ✅ subido | feature/shop-board | `c1f74b58` | Pestaña "Shop boards" en la barra de abajo; Edits como antes |
| 85 | 2026-11-12 21:21 | ✅ subido | feature/shop-board | `f8ca1aa8` | Shop board: mover productos a mano + boards guardados en Edits › Shop boards |
| 84 | 2026-11-12 19:41 | ✅ subido | feature/shop-board | `2ccb453d` | Mismo código que el 83 (re-subida: Apple no procesó el 83) |
| 83 | 2026-11-12 17:42 | ❌ Apple no lo procesó (no aparece en TestFlight) | feature/shop-board | `2ccb453d` | Shop board: los links se piden según dónde se publica (TikTok Shop / Amazon) |
| 82 | 2026-11-12 15:12 | ✅ subido | feature/shop-board | `e8d4b60f` | Arreglo: elegir una foto ya no cierra todo el Shop board |
| 81 | 2026-11-12 13:32 | ✅ subido | feature/shop-board | `03fc369f` | Shop board: armar un board de productos 9:16 en el iPhone y compartirlo |
| 80 | 2026-11-11 | ✅ subido | feature/broll-after-stop | `262c9378` | B-roll v2: Upload con B-roll en 2 pasos, fotos, orden 1-2-3 y "Keep this order" |
| 79 | 2026-11-10 22:15 | ✅ subido | feature/broll-after-stop | `5ad00288` | "+ B-roll" en Grabar: después de STOP, cámara de B-roll y "Ready to edit" |
| 78 | 2026-11-09 13:44 | ✅ subido | feature/clon-ar-autopausa | `71ae403e` | Modos Talk / B-roll en Grabar; la cámara ya cabe en la pantalla |
| 77 | 2026-11-08 20:52 | ✅ subido | feature/clon-ar-autopausa | `e5895e3a` | Clon AR (beta), auto-pausa por voz y B-roll en Grabar; aviso de borrado |
| 76 | 2026-11-07 15:18 | ✅ subido | build/apple-signup | `a2bb7fd0` | Sign in with Apple para todos; los invitados deben iniciar sesión |
| 75 | 2026-11-07 15:15 | ❌ falló | build/apple-signup | `f55d379c` | Falló la subida, no llegó a TestFlight |
| 74 | 2026-11-06 18:11 | ✅ subido | build/apple-signup | `ec168b3c` | La primera vez pide Sign in with Apple; no más cuentas de invitado nuevas |
| 73 | 2026-11-06 17:03 | ✅ subido | build/privacy-create | `04c49670` | Estilo 3D suave en Create; texto de privacidad corregido |
| 72 | 2026-11-04 18:43 | ✅ subido | build/clon-and-style | `96b960a1` | Estilo 3D suave en todas las pantallas que quedaban planas |
| 71 | 2026-11-04 14:24 | ✅ subido | build/clon-and-style | `980368ae` | "Plan my week" pasa a llamarse "Week Plan" |
| 70 | 2026-11-04 12:49 | ✅ subido | build/clon-and-style | `f8fd8824` | Plan rediseñado; armar el plan en un solo paso; texto se mueve con los dedos |
| 69 | 2026-10-30 21:37 | ✅ subido | build/clon-and-style | `f68f6c28` | Ajustes del Texto y la hoja Fonts / Style |
| 68 | 2026-10-30 19:33 | ✅ subido | build/clon-and-style | `32e1f587` | Editor: nueva barra, herramienta Texto, Duplicar, hoja Fonts / Style |
| 67 | 2026-10-30 12:07 | ✅ subido | build/clon-and-style | `1b839550` | Aviso "casi no hay voz en este video" en el editor |
| 66 | 2026-10-29 21:45 | ✅ subido | build/clon-and-style | `0e8a9663` | Videos de galería sin voz ya no fallan; Clon ya no sale más claro |
| 65 | 2026-10-29 20:49 | ✅ subido | build/clon-and-style | `6b1ff40b` | Solo pruebas automáticas del Clon |
| 64 | 2026-10-29 19:58 | ✅ subido | build/clon-and-style | `3df55022` | Split se convierte en Clon (beta) con silueta |
| 63 | 2026-10-29 15:58 | ✅ subido | feature/home-bubbly | `96140e74` | Ícono de la app con la bolsa más grande |
| 62 | 2026-10-29 13:09 | ✅ subido | feature/home-bubbly | `8283de25` | Estilo 3D "bubbly" en todas las pantallas y en el editor |
| 61 | 2026-10-29 10:41 | ✅ subido | feature/home-bubbly | `0fa60d58` | Nuevo inicio de Create en 3D; videos pesados empiezan más rápido |
| 60 | 2026-10-28 10:49 | ✅ subido | build/split-and-speed | `670442d0` | Mismo código del build 59, subido otra vez |
| 59 | 2026-10-27 19:20 | ✅ subido | build/split-and-speed | `670442d0` | Nuevo "Split clone" en Grabar |
| 58 | 2026-10-27 17:44 | ✅ subido | feature/white-indigo | `d26267d9` | Silenciar / volumen por parte ya funciona de verdad |
| 57 | 2026-10-27 15:32 | ✅ subido | feature/white-indigo | `fa43632e` | Volumen dice qué parte cambia; botones sin cortarse |
| 56 | 2026-10-26 20:25 | ✅ subido | feature/white-indigo | `1475a61f` | "Your results" más animado |
| 55 | 2026-10-26 18:45 | ✅ subido | feature/white-indigo | `5850059a` | "Your results" por semana, mes y total |
| 54 | 2026-10-26 18:19 | ✅ subido | feature/white-indigo | `d7a1e05b` | Nueva pantalla Perfil › Your results |
| 53 | 2026-10-26 17:41 | ✅ subido | feature/white-indigo | `e75e9a7b` | Una sola entrada al Plan desde Edits, Products y Export |
| 52 | 2026-10-26 14:48 | ✅ subido | feature/white-indigo | `19a27279` | Edits › Posted y confirmar publicación en TikTok |
| 51 | 2026-10-26 13:03 | ✅ subido | feature/white-indigo | `96f72a49` | Plan "opción B": los próximos 7 días |
| 50 | 2026-10-25 16:10 | ✅ subido | feature/white-indigo | `82387ee8` | Inicio del Plan por día; elegir varios videos para el Plan |
| 49 | 2026-10-24 17:39 | ✅ subido | feature/white-indigo | `97ffa9d3` | Plan my week: filas Desde / Hasta que caben |
| 48 | 2026-10-24 17:24 | ✅ subido | feature/white-indigo | `3dc96de1` | This week con dos videos por fila |
| 47 | 2026-10-24 17:07 | ✅ subido | feature/white-indigo | `2c84b832` | Plan my week en una sola pantalla; Export "WHERE TO?" |
| 46 | 2026-10-24 14:47 | ✅ subido | feature/white-indigo | `415f1987` | Plan · Today con un solo botón de TikTok |
| 45 | 2026-10-24 12:25 | ✅ subido | feature/white-indigo | `6f79bd27` | Anillo de carga único; pantallas de error en White Indigo |
| 44 | 2026-10-23 21:56 | ✅ subido | feature/white-indigo | `6a1ec805` | Editor en colores White Indigo |
| 43 | 2026-10-23 20:09 | ✅ subido | feature/white-indigo | `939d8204` | Cámara, Perfil y hojas en White Indigo |
| 42 | 2026-10-23 18:50 | ✅ subido | feature/white-indigo | `d21b4f2d` | Hoja "What are you promoting?" antes de crear |
| 41 | 2026-10-23 17:57 | ✅ subido | feature/white-indigo | `a29a6e0c` | Nuevo Create White Indigo; avisos push de Apple |
| 40 | 2026-10-23 16:32 | ✅ subido | feature/white-indigo | `707ac939` | Primer build con el diseño blanco "White Indigo" |
| 39 | 2026-10-23 11:20 | ✅ subido | feature/ios-build24 | `61f37247` | Bulk / Mix: un solo aviso cuando todo está listo |
| 38 | 2026-10-23 05:12 | ✅ subido | feature/ios-build24 | `39a80d21` | Aviso "está tardando un poco más" |
| 37 | 2026-10-22 21:59 | ✅ subido | feature/ios-build24 | `568af596` | Exportar en el iPhone desde el original (hasta 4K) |
| 36 | 2026-10-22 18:01 | ✅ subido | feature/ios-build24 | `97acf237` | Videos pesados se aligeran antes de subir |
| 35 | 2026-10-22 13:16 | ✅ subido | feature/ios-build24 | `9c162aa2` | Solo modo oscuro por ahora |
| 34 | 2026-10-22 12:45 | ✅ subido | feature/ios-build24 | `277e759c` | Intro, guía de uso y teleprompter |
| 33 | 2026-10-22 09:43 | ✅ subido | feature/ios-build24 | `8eefff75` | Toda la app en español; nuevo menú You / Perfil |
| 32 | 2026-10-21 20:13 | ✅ subido | feature/ios-build24 | `5d96646d` | Voice over como el Figma; keyframes tipo CapCut; Post to TikTok |
| 31 | 2026-10-21 12:39 | ✅ subido | feature/ios-build24 | `382668b7` | Plan · Goal v2; menú ••• en Edits |
| 30 | 2026-10-20 21:50 | ✅ subido | feature/ios-build24 | `77f3dd22` | Plan my week (Meta / Semana / Día) con recordatorios |
| 29 | 2026-10-20 16:33 | ✅ subido | feature/ios-build24 | `b418c31d` | Mix nuevo; Mix y Bulk pasan a Plan |
| 28 | 2026-10-20 11:22 | ✅ subido | feature/ios-build24 | `02899145` | Edits · Products (marcas y productos) |
| 27 | 2026-10-19 13:28 | ✅ subido | feature/ios-build24 | `ae01af99` | Exportar con mensajes claros y "Try again" |
| 26 | 2026-10-19 12:21 | ✅ subido | feature/ios-build24 | `894eca38` | Bulk manda datos de grupo al servidor |
| 25 | 2026-10-18 18:50 | ✅ subido | feature/ios-build24 | `b5eeb02b` | Sin "Step x of 8" en Procesando |
| 24 | 2026-10-18 17:56 | ✅ subido | feature/ios-build24 | `ba4b4e01` | Procesar en segundo plano; Edits · Processing |
| 23 | 2026-10-18 14:05 | ✅ subido | feature/ios-build23 | `ba4cc251` | "Audio primero" e "iCloud liviano" |
| 22 | 2026-10-18 12:24 | ✅ subido | feature/ios-build22 | `1c9dc50b` | Subidas que terminan aunque la app se cierre |
| 21 | 2026-10-16 21:54 | ✅ subido | feature/figma-part1 | `8e67e7ec` | Subidas lentas y en segundo plano que terminan |
| 20 | 2026-10-16 21:21 | ✅ subido | feature/figma-part1 | `8ed95b4c` | Partes del video por una conexión normal |
| 19 | 2026-10-16 21:00 | ✅ subido | feature/figma-part1 | `8cd2f22c` | Ya no se queda en "Uploading 0 %" |
| 18 | 2026-10-16 17:02 | ✅ subido | feature/figma-part1 | `04cfff45` | Arreglos de lo que falló en el iPhone con el build 17 |
| 17 | 2026-10-16 11:36 | ✅ subido | feature/figma-part1 | `64e107b4` | Sonidos, volumen por clip, limpiar voz, keyframes |
| 16 | 2026-10-15 16:06 | ✅ subido | feature/figma-part1 | `30e8f9c3` | Editor v5: Audio, Volumen, Velocidad; privacidad y términos |
| 15 | 2026-10-14 17:11 | ✅ subido | feature/figma-part1 | `8040c98b` | Overlays y B-roll reales; arrastrar clips; exportar mejorado |
| 14 | 2026-10-14 12:51 | ✅ subido | feature/figma-part1 | `b517efe3` | Recortar clips por los bordes; voice over mejorado |
| 13 | 2026-10-13 20:52 | ✅ subido | feature/ios-captions-v2 | `993ebbb2` | Editor más rápido y una sola forma de guardar |
| 12 | 2026-10-13 19:39 | ✅ subido | feature/ios-captions-v2 | `9b3aae67` | Rediseño del Editor v4; Espejo en la cámara |
| 11 | 2026-10-13 18:07 | ✅ subido | feature/ios-captions-v2 | `d3a7ee26` | Editor v4 del Figma |
| 10 | 2026-10-13 12:55 | ✅ subido | feature/ios-captions-v2 | `92d0e94c` | B-roll visible en la pista de video |
| 9 | 2026-10-13 03:02 | ✅ subido | feature/ios-captions-v2 | `b3a4572c` | Editor v2 del Figma reemplaza el editor viejo |
| 8 | 2026-10-12 20:29 | ✅ subido | feature/ios-captions-v2 | `2356d0c2` | Arreglos del editor tras la revisión en el iPhone |
| 7 | 2026-10-12 19:49 | ✅ subido | feature/ios-captions-v2 | `83d0c51e` | El editor por fin carga el borrador |
| 6 | 2026-10-12 19:06 | ✅ subido | feature/ios-captions-v2 | `528e70d2` | Home Hub, Procesando con progreso real, pantalla Ready |
| 5 | 2026-10-12 18:14 | ✅ subido | feature/ios-captions-v2 | `f113e707` | Arreglo: los videos no se subían desde el iPhone |
| 4 | 2026-10-12 16:42 | ✅ subido | feature/ios-captions-v2 | `f2bcf167` | Diseño Figma parte 1: pestañas, cámara, galería, Edits, You |
| 3 | 2026-10-12 13:04 | ✅ subido | feature/ios-captions-v2 | `3e3c6814` | Primer build que llegó a TestFlight |
| 2 | 2026-10-12 13:03 | ❌ falló | feature/ios-captions-v2 | `d90bfc50` | Segundo intento, no llegó a TestFlight |
| 1 | 2026-10-12 13:01 | ❌ falló | feature/ios-captions-v2 | `d90bfc50` | Primer intento, no llegó a TestFlight |

---

## Rama · ícono al 80 % (27 nov, en el build 113)

- PO (build 112): "debe ser más pequeño… muy grande al tamaño del recuadro pierde visión de lo que es" → eligió
  **80 %**: la misma imagen reducida al 80 % y centrada sobre negro (#020104), con el borde fundido para que no se
  vea el corte.

## Rama · ícono: carrito plateado más grande (27 nov, en el build 112)

- PO: "cambia el ícono en el testflight por este": el carrito plateado sobre negro con brillo azul-morado, sin
  etiqueta, **más grande y centrado** (ocupa casi todo el ícono). Imagen de la PO, 1024×1024 RGB, puesta tal cual.

## Rama · ícono sin etiqueta $ (26 nov, en el build 111)

- PO: "cambia el ícono por este entonces": el mismo carrito plateado sobre negro con brillo azul-morado, **sin la
  etiqueta $**. Imagen de la PO, 1024×1024 RGB, puesta tal cual en AppIcon-1024.png (reemplaza al del build 110).

## Rama · el ícono mostraba "44" en rojo (26 nov, en el build 111)

- PO: "¿por qué el ícono del app en mi iPhone tiene 44 notificaciones?". Causa: el número rojo es la cuenta de avisos
  del servidor ("Your cut is ready", "Mix ready"…) que la app nunca marcaba como vistos; la pantalla de avisos ya no
  existe, así que `markAllRead()` no se llamaba nunca y el número solo subía (hasta 50). Arreglo: al abrir o volver a
  la app se marcan como vistos y el número se borra; los avisos nuevos con la app cerrada siguen sumando hasta abrirla.

## Rama · ícono final: carrito plateado sobre negro (26 nov, en el build 110)

- PO: "este es el ícono para subir en el nuevo testflight": carrito **plateado** con pantalla azul, etiqueta $
  rosada, **fondo negro con brillo azul-morado**. Imagen de la PO, 1024×1024 RGB, puesta tal cual en
  AppIcon-1024.png (reemplaza al blanco del build 109).

## Figma · Inicio v10 con Selly (27 nov, solo diseño)

- La PO nombró a la mascota **Selly** (robot lila, cabeza de pantalla con cara neón, play en el pecho) y mandó su imagen.
- Figma, página 01: nuevo frame **3119:470** "Inicio v10 · Selly (mascota) + CutSell.ai" (copia de v9 3116:468, que no se tocó).
  Espacio "Selly (arrastra la imagen de Selly aquí)" 203×330 en (94,128) y una instancia de Logo/Horizontal (3003:5928) de 170 px debajo.
- La imagen no se puede subir a Figma desde aquí (proxy); la PO la arrastra al espacio. Mockup compuesto aparte para verlo.
- Pendiente de la PO: permiso para guardar el arte de Selly en el repo público; el logo de Figma aún usa la bolsa vieja, no el carrito nuevo.
- **v11 (3120:486, 27 nov):** Selly más pequeña (200 px) parada sobre un piso suave con sombra. Logo sin cambiar (la PO lo va a cambiar).
- **v12 (3121:502, 28 nov):** encabezado en capa propia estilo TikCut con el degradado de Create (azul #2E7AFF → morado #8C4DFF) y brillos suaves; "Good morning, Swanny" sin la mano, blanco 24 px; "Create · Edit · Post = **Sale**" blanco con Sale en rosa claro; avatar blanco translúcido; el contenido va en una tarjeta blanca con esquinas de 32 px arriba.
- **v13 (3122:518, 28 nov):** logo CutSell.ai en el encabezado (letras blancas, ".ai" rosa claro; el logo se cambiará después); "Good morning, Swanny" centrado debajo de Selly, estilo Claude, 26 px oscuro, con "Create · Edit · Post = Sale" debajo; Record/Upload debajo del saludo; la tarjeta blanca va de y 120 a 656 (termina antes de "Editing with") con esquinas redondeadas abajo también.
- **v14 (3123:520, 28 nov):** igual que v13, pero el degradado de Create cubre toda la pantalla: la tarjeta blanca flota encima y debajo de ella siguen el azul→morado, "Editing with" y la barra (blancas).
- **v15 (3124:522, 28 nov):** Record y Upload como botones de la cámara del iPhone, más abajo en la tarjeta (centro y=584): aro blanco de 66 px con borde gris; Record = punto rosa (#F23468) como el botón de grabar; Upload = cuadro redondeado como el "stop" pero con el degradado de Create y flecha blanca. Texto chico debajo de cada uno. Las pastillas viejas quedan ocultas en el frame.
- **v16 (3125:524, 28 nov):** como TikCut: "Good morning, Swanny" (blanco 28 px) y "Create · Edit · Post = Sale" (blanco, Sale rosa claro) arriba en la barra de color, debajo del logo; la tarjeta blanca empieza en y 192; Selly y los botones de cámara centrados dentro.
- **v17 (3126:526, 28 nov):** mismas medidas y orden que TikCut (captura de la PO): fila logo/perfil centrada en y 88 (perfil 34 px), saludo 23 px en y 121, frase 15 px debajo, tarjeta gris claro desde y 198 con esquinas de 28 px y hasta abajo (como TikCut), Selly 200 px en y 257–457, botones de cámara donde TikCut tiene "Tap + to start" y sus botones, "Editing with" en y 667 y barra en y 753.
- **v18 (3127:528, 28 nov):** como el ejemplo de la PO (mascota sobre fondo de color): sin tarjeta blanca; fondo de pantalla completa de arriba a abajo #2E7AFF → #6B66FF → #9E8CFF → #E6E0FF (claro abajo); piso de Selly blanco suave; aros de los botones blancos y textos Record/Upload en blanco; misma organización y medidas de v17.
- **v19 (3128:10402, 28 nov):** fondo de v18 + encabezado con el formato de TikCut: cuadrito de 32 px (blanco 22 %, esquinas 9) con play blanco, "CutSell.ai" 18 px blanco (".ai" rosa claro) a su lado, perfil 34 px a la derecha; saludo 22 px y frase 15 px como "Up late, Swanny". El logo horizontal viejo queda oculto en el frame. El play del cuadrito es provisional hasta el logo nuevo.
- **v20 (3129:532, 28 nov):** igual que v19 con letra más pequeña arriba: "CutSell.ai" 16 px, saludo 19 px, frase 13 px.
- **v21 (3130:534, 28 nov):** igual que v20 con el fondo al revés: morado arriba (#8C4DFF) → #6661FF → azul (#2E7AFF) → azul muy claro abajo (#D1E5FF).
- **Imagen de la PO (28 nov):** pantalla de inicio con logo nuevo (carrito + "CutSell.ai"), globos Hello/¡Hola!/Bonjour!, Selly con teléfono y producto, y el carrito. Se adaptó a los colores de v21 (morado arriba, azul abajo), el carrito del logo se cambió por el carrito negro del centro y las letras gruesas blancas llevan relieve 3D (borde lila oscuro y sombra). **Elegido por la PO: logo blanco 3D.** La versión negra queda para fondos claros. Solo es imagen (no en Figma: la subida de imágenes está bloqueada).
- **Animación de Selly (29–30 nov):** la PO hizo el video en Seedance (1664×1248, 11.4 s) sobre el fondo exacto del escenario; se puso en la pantalla nueva con ajuste de color por fila y bordes difuminados. El video trae los globos dentro (no se van a los 10.5 s). **30 nov: la PO pidió quitar "Create · Edit · Post = Sale"** del encabezado; queda solo el logo, el perfil y "Good morning, Swanny". Falta: permiso para guardar el video (repo público o R2) antes de ponerlo en la app.
- **Saludo (30 nov, PO):** una sola línea, sin negrita, letra **Fredoka Regular**, un poco separado del logo, sin "Create · Edit · Post = Sale". Textos por hora: 5–12 "Early bird, Swanny 🐦" · 12–18 "Afternoon, Swanny ☀️" · 18–22 "Evening, Swanny 🌙" · 22–5 "Up late, lil' owl, Swanny 🦉" (madrugada pendiente: "Up late, lil' owl" o "Lil' owl"). Figma: 4 frames **v22** (3131:536 mañana, 3131:619 tarde, 3131:702 noche, 3131:785 madrugada), copia de v21; el logo de Figma sigue siendo el provisional (la imagen del logo 3D no se puede subir desde aquí). Fredoka es OFL (gratis, uso comercial).
- **Decisiones PO (30 nov 11:06):** madrugada = "Up late, lil' owl, Swanny 🦉"; el video y el logo van en **R2** (no en el repo público); se usa el video de **Seedance con los globos dentro**. Archivos listos para R2: `selly_home_v1.mp4` (1170×878, 11.4 s, 24 fps, 0.8 MB, color ajustado al fondo), `selly_home_final.png` (último cuadro, para cuando no se reproduce) y `cutsell_logo_white3d.png` (409×175, transparente). Claude no puede subir a R2 (no tiene ni lee llaves): la PO los sube y pasa la URL pública.
- **Video Selly v2 (30 nov 12:23, PO eligió A = usarlo tal cual):** nuevo video de Seedance (2880×2160, 13.1 s): carrito lleno de productos, saca el pouch, selfie con guiño y globos (se van a los 8 s), y termina con lentes de sol. Errores aceptados por la PO: dos "play" en el carrito a los 2.8 s, Selly de espaldas sin pantalla y carrito volteado de 3.0 a 3.3 s, y el texto del pouch a ratos mal escrito. Para R2: `selly_home_v2.mp4` (1170×878, 24 fps, 1.8 MB, color ajustado al fondo, reemplaza a v1), `selly_home_final.png` (Selly con lentes) y `cutsell_logo_white3d.png`.
- **Logo 4K (30 nov 12:30):** rehecho desde cero, no agrandado: Poppins ExtraBold con esquinas suavizadas, "CutSell." blanco con relieve lila y sombra morada, "a" naranja→rosa→morado, "i" azul→morado con punto de esfera celeste. 4982×1068 PNG transparente; reemplaza a `cutsell_logo_white3d.png` para R2. Poppins es OFL.
- **PO (30 nov 12:31):** la tarjeta "Editing with" solo debe aparecer cuando la persona presiona Create (por confirmar el detalle).
- **Logo final (30 nov 13:58):** la PO generó en otra conversación el logo blanco 3D con su forma original y el punto blanco. Se le quitó el fondo morado (rembg + corte por color): `cutsell_logo_white3d.png` 3403×763 PNG transparente, para R2. Reemplaza a las versiones anteriores (la rehecha con Poppins y la convertida a mano quedaron descartadas).
- **PO (30 nov 14:05):** se quita el video `selly_home_v2.mp4`; el inicio usa la imagen fija `selly_home_final.png` (Selly con lentes de sol junto al carrito). A R2 van solo 2 archivos: `cutsell_logo_white3d.png` y `selly_home_final.png`.
- **Corrección PO (30 nov 14:06):** el video es obligatorio; se rehízo `selly_home_v2.mp4` igual que antes. A R2 van los 3 archivos: video, `selly_home_final.png` y logo.
- **Vista previa completa (30 nov 14:20):** inicio con logo blanco 3D, saludo Fredoka, video de Selly (queda con lentes), Record/Upload estilo cámara y barra; la tarjeta "Editing with" ya no está fija: aparece al tocar Create (resto de la pantalla se oscurece). Falta: URLs de R2 y confirmar ese comportamiento antes de programarlo.
- **Figma v23 (30 nov 14:28):** 3132:544 "Inicio v23 · final (sin Editing with)" y 3132:627 "Inicio v23 · al tocar Create" (oscurecido + tarjeta Editing with). Espacios para arrastrar: logo (`cutsell_logo_white3d.png`) y Selly (video/`selly_home_final.png`), porque Claude no puede subir imágenes a Figma.
- **Edit with v4 (30 nov 14:40):** PO eligió "Selly haciendo cada cosa" en tarjetas grandes. Figma 3133:548 (copia nueva, v3 3100:427 sin tocar): rejilla 2×3 de tarjetas con espacio de imagen por modo (Create, B-roll, Sales Mix, Voiceover SOON, Week Plan, Shop board NEW). Higgsfield generó 6 imágenes de Selly (Nano Banana 2, 2K, 18 créditos): jobs df25d4e7, fd35163c, d03a4285, 0bd6cfb7, 686592f2, a8d9a4aa. Claude no puede descargarlas ni subirlas a Figma: la PO las revisa y las manda o arrastra.
- **Videos por modo (30 nov 14:58, PO eligió A):** Seedance 2.0, 1080p, 7 s, 4:3, sin audio, 84 créditos c/u (420 total). Jobs: B-roll 12a05994, Sales Mix 463cea6f, Voiceover c96f5efe, Week Plan 21a6abb7, Shop board 7fca8501. Idea: al elegir un modo en "Edit with", el escenario de inicio reproduce la animación de ese modo una vez y queda en su pose final; Create usa `selly_home_v2.mp4`.
- **Etiquetas por modo (30 nov 16:30, PO):** el nombre del modo se pone en la app encima del video (no dentro del video): "B-roll" cuando aparece el recuadro del pouch, "Sales Mix" cuando se multiplican los clips, "Voiceover" con el micrófono, "Week Plan" con el calendario, "Shop board" con el tablero. Aparece como sticker con animación suave; nítido y traducible. Sin costo de créditos.
- **B-roll listo (30 nov 16:58):** video de Seedance (1664×1248, 7 s) ajustado al fondo; el recuadro del pouch aparece a ~3.3 s y la etiqueta "B-roll" (Fredoka SemiBold, píldora naranja→rosa→morado) sale a 3.45 s con rebote suave encima del recuadro. Para R2: `selly_mode_broll.mp4` (1170×878, 1 MB) y `selly_mode_broll_final.png`. La etiqueta la dibuja la app.
- **B-roll v2 con POV (30 nov 17:25, job 54cae00d, 84 créditos):** toma completa con el pouch en la mano (0–2.5 s) → corte a POV de su mano con el pouch (2.5–4.95 s) → regresa a la toma inicial (guiño) y queda quieta. La etiqueta "B-roll" aparece al cortar al POV (2.55 s) arriba del escenario y se va al regresar (4.95 s). Reemplaza `selly_mode_broll.mp4` / `selly_mode_broll_final.png` para R2.
- **Pantalla por modo, estilo TikCut (30 nov 17:35, PO mandó 6 capturas de TikCut):** al elegir un modo, la pantalla de inicio cambia entera: animación de Selly del modo, botón "+" junto a Selly, título "Tap (+) to add clips", frase corta del modo, Record/Upload y la tarjeta "Editing with · <modo>" visible abajo (en TikCut la tarjeta siempre se ve). Mockup B-roll: "Talk with your product. Selly adds the close-up shots on top." Pendiente: decidir si la tarjeta queda siempre visible (como TikCut) o solo al tocar Create, y frases de los otros modos.
- **Flujo Create propio (30 nov 17:41, PO: "no es copiar a TikCut, es nuestra versión"):** (1) tocar Create en la barra sube el menú "Create with" (Create, B-roll UPDATED, Sales Mix NEW, Voiceover SOON, Shop board NEW); (2) al elegir un modo, la pantalla de inicio cambia a ese modo: animación de Selly, botón "+", "Tap + to start", frase del modo y chip "Editing with <modo>"; sin Record/Upload en la pantalla; (3) tocar "+" abre un cuadro "Add your clips" con Record y Upload. Mockup: Flujo_Create_BRoll.png. Pendiente: aprobación de la PO.
- **Corrección PO (30 nov 17:47):** sin "+" ni "Tap + to start" (eso es de TikCut). Al elegir un modo, la pantalla queda igual que la principal (Record/Upload estilo cámara), solo cambia la animación de Selly, el chip "Editing with <modo>" y una frase corta del modo. Mockup: Flujo_Create_BRoll_v2.png.
- **Fondo con productos (30 nov 17:55, PO):** en vez de las burbujas, siluetas blancas muy suaves (5–8 % de opacidad) de productos: guitarra, tacón, cartera, monedero, lentes, tenis, signo $ y 2 etiquetas con "SALE" calado, grandes y giradas, con el mismo formato que las burbujas. Mockup: Inicio_fondo_productos.png. Se aplica a todas las pantallas del proceso. Pendiente aprobación; en la app se dibujarían como imágenes propias (no emoji).
- **Menú "Create with" con Selly (30 nov 18:02):** la PO mandó las 6 imágenes de Higgsfield (2400×1792). Mockup Menu_Create_with_Selly.png: hoja que sube al tocar Create, tarjetas grandes en 2×3 (Create, B-roll UPDATED seleccionado, Sales Mix NEW, Voiceover SOON, Week Plan, Shop board NEW) con la imagen de Selly arriba y nombre + frase abajo; fondo con siluetas de productos detrás. Imágenes para R2: selly_mode_<modo>.png.
- **Menú aprobado (30 nov 18:03, PO: "me encanta"):** Figma "Create with v5" (copia de 3133:548) con textos finales, B-roll seleccionado y etiquetas; espacios de imagen nombrados `selly_mode_<modo>.png` para arrastrar.
- **Historias por modo (30 nov 19:34):** Seedance 1080p 7 s, 84 créditos c/u (336): Sales Mix c9c5c394 (abanico de clips → se multiplican → brazos abiertos), Voiceover ed13a249 (micrófono → POV del video del pouch con ondas → pulgar arriba), Week Plan e3512c2f (videos en la mano → vuelan al calendario → señala), Shop board 12acb034 (tablero vacío → productos aparecen → lo muestra). Las 3 tomas con cortes; la etiqueta del modo sale en el corte (en la app). Create usa el video de inicio. Idea de loop sin lentes descartada por la PO.
- **Shop board v3 aprobado (30 nov 21:09, PO: "perfecto"):** job 31ed6e32 — tablero vertical tipo historia con título "My winter favs" y look de invierno coordinado (abrigo camel, suéter crema, jeans, botines café, gorro, cartera), cada prenda una vez. Versiones anteriores (c13865b0 tenis repetidos, 43d5c6aa, 12acb034 cuadrícula con fondos) descartadas. Imagen de menú nueva 7922faf3 pendiente de revisar (era el concepto "Amazon finds", no el de invierno).
- **Voiceover armado (30 nov 21:25):** video ed13a249 (micrófono → POV del pouch con ondas → pulgar arriba y guiño; cortes 2.5 s y 5.0 s). Cadena Create→menú (Voiceover seleccionado)→pantalla del modo con chip "Editing with Voiceover", frase "Talk over your clips. Selly syncs your voice." y etiqueta "Voiceover" en el corte. Herramienta reutilizable para los demás modos (scratchpad tools/modechain.py).
- **Sales Mix (1 dic):** Seedance f7586fb0 puso cada parte en un celular distinto (mal). Se corrigió la parte del medio (2.5–5 s) con animación hecha por código: columnas HOOK/CORE/CTA con clips reales (cuadros de los videos de B-roll, Voiceover e inicio) → se pegan en la línea de tiempo → el celular reproduce hook→core→CTA con barra de progreso; 3 combinaciones = 3 celulares. Tomas 1 y 3 de Seedance se mantienen. Cadena: Cadena_Create_SalesMix.mp4. Imagen de menú nueva (cf1c7d35) pendiente.
- **Sales Mix · plantillas nuevas (1 dic, Figma):** 3135:548 "grabar partes": encabezado degradado con Selly, "Record once. Mix every version.", tarjeta de producto, partes Hook (rosa) / Body (azul) / Benefit (morado) / CTA (verde) con clips y "+", "+ Add part", pie "2 hooks × 2 bodies × 1 benefit × 2 CTAs = 8 videos" y botón "Mix 8 videos". 3135:612 "elegir videos → editor": "8 videos ready", tarjetas verticales con su receta (H1 B2 Be1 C1), selección con ✓, botones "Save all 8" y "Edit 3 videos" (abre el editor). Referencia: pantalla actual de la app (Sales Mix) y Mixer de TikCut. Falta: aprobación de la PO.
- **Sales Mix v3 sobrio (1 dic, PO: "más sobrio, mucho color"):** Figma 3136:548 / 3136:612 (copias; v2 sin tocar). Fondo blanco/gris claro, encabezado blanco con línea fina, textos negro/gris, clips y videos en gris oscuro, etiquetas de receta grises, un solo acento índigo #4B43D6 (botones, "Change", selección). Solo Selly lleva color.
- Sales Mix v4 (Figma 3137:548 setup / 3137:612 resultados): mismos colores de la pantalla de inicio (lavanda/azul claro, degradado morado→azul en botones). Reemplaza v3 oscuro. Solo diseño.
- Sales Mix v5 (Figma 3138:2 setup / 3138:66 resultados): basado en v2 (encabezado y botones morado→azul de marca). Los cuadros del medio ya no son rosado/verde/azul: clips, videos, números y etiquetas en morado→azul de marca. Solo diseño.
- Sales Mix v5 vacío (Figma 3139:612): pantalla antes de grabar. Cada parte solo tiene el cuadro de rayas con +, "0 clips", botón Mix apagado hasta tener 1 clip por parte. Los cuadros de color de v5 son relleno (en la app real va la foto del video). Solo diseño.
- Sales Mix v6 (Figma 3140:2 con clips / 3140:66 vacío): números 1-4, cuadro de rayas y + con color por parte como v2 (Hook rosado #F23496, Body azul #2E7AFF, Benefit morado #8C4DFF, CTA verde #1EBE6E). Cuadros de video siguen como relleno de marca. Solo diseño.
- Sales Mix v6 resultados (Figma 3141:2): etiquetas H/B/Be/C con el color de su parte (rosado, azul, morado, verde) y letra blanca, igual que los números 1-4. Solo diseño.
- Sales Mix v6 grabar clip de una parte (Figma 3142:548): clon de la cámara E1. Arriba pasos Hook/Body/Benefit/CTA (Hook activo en rosado), tarjeta "HOOK IDEA" con la idea de qué decir, chip "1 Hook · clip 3" en lugar de + B-roll, tiempos 5s/10s/15s y aro del botón en el color de la parte. Solo diseño.
- Sales Mix v6 grabar clip (3142:548): PO pidió los tiempos largos de siempre para Record: 10m / 60s / 3m (60s marcado en el color de la parte). Solo diseño.
- Sales Mix v6 toca + (Figma 3144:4): PO eligió opción A. Al tocar + de una parte sale una hoja "Add a Hook clip" (número y color de la parte) con los mismos botones Record y Upload del inicio, y Cancel. Record abre la cámara del Sales Mix (3142:548); Upload abre la galería y el clip entra en esa parte. Solo diseño.
- Sales Mix v6 Selly mezclando (Figma 3145:2): al tocar Mix 8 videos. Encabezado de marca, Selly Sales Mix al centro (lugar para la animación selly_mode_salesmix), barra de avance "3 of 8 ready", tarjeta "Now mixing · video 4" con H2+B2+Be1+C1 en colores de parte, 8 cuadritos (listos, mezclando, en espera) y aviso de que puede salir de la pantalla. Solo diseño.
- Sales Mix v6 editor con 3 videos (Figma 3146:10420): clon del "14 · Editor base". Arriba selector Video 1 / 2 / 3 con puntos de color por parte (H, B, Be, C), título "3 videos", botón "Export 3", vista del video un poco más pequeña y botón "Apply to all 3" (encendido: lo que se edita se aplica a los 3). Línea de tiempo y herramientas iguales al editor base. Solo diseño.
- Sales Mix v7 (PO: se edita un solo video a la vez; los 8 ya quedan mezclados, cada uno diferente). Resultados v7 (Figma 3148:2): sin checks ni selección; "Tap one to edit it"; un botón "Save all 8 to Edits". Editor v7 (3148:98): editor base de 1 video, título "Mix 1", arriba la cadena H1→B1→Be1→C1 y en la línea de tiempo el video ya cortado en Hook · Body · Benefit · CTA con el color de cada parte. Se quitó el selector de 3 videos y "Apply to all" (v6 3146:10420 queda solo como historia). Solo diseño.
- Menú Create with: tarjetas nuevas para Sales Mix (imagen cf1c7d35, clips de colores → 3 celulares), Week Plan ("Weekly planner" con M T W T F S S, imagen f6ce3466 elegida por PO; la anterior no le gustó) y Shop board (sacada del video "My winter faves" 31ed6e32, sin créditos). Cadena Create → Shop board lista. Animación nueva de Week Plan hecha (db534b28, 84 créditos aprobados); falta que PO la pegue para armar su cadena. Archivos: selly_mode_salesmix_v2 / weekplan_v2 / shopboard_v2.png. Solo diseño.
- Cadenas Create → modo listas para los 5 modos con el menú nuevo: Cadena_Create_BRoll_v2, Voiceover_v2, SalesMix_v2, WeekPlan (video db534b28 "Weekly planner"), ShopBoard. Solo diseño (preview en el scratchpad, no en el repo).
- PO: en el modo Sales Mix el inicio NO lleva Record/Upload (se graba adentro con el + de cada parte). Nuevo Figma 3151:2 "Inicio · modo Sales Mix": chip Editing with Sales Mix, frase y un solo botón "Start Sales Mix →" (degradado de marca) que abre la pantalla de Sales Mix. Video de flujo completo actualizado (Flujo_SalesMix_completo.mp4, preview en scratchpad). Solo diseño.
- Revisión de la estructura actual (app + Figma) antes de los botones por modo: Sales Mix (app: producto → Hook/Body/Benefit/CTA → + = Choose from Photos / Record → How many → Edits); Week Plan (app: botón Week Plan lleva a Plan → Plan my week, elige videos Ready + ajustes → Build plan → This week; Figma 3015:584); Shop board (app: Add products → Shape it → Choose a style → Your board → Share; Figma página 10). Ninguno de los 3 graba desde el inicio. Nuevos Figma: 3152:4239 "Inicio · modo Week Plan" (botón Plan my week) y 3152:4310 "Inicio · modo Shop board" (botón Make a board). Create y B-roll siguen con Record/Upload. Falta en el diseño nuevo de Sales Mix el paso "How many videos" que ya existe en la app. Solo diseño.
- Hoja "What are you promoting?" (producto y marca) en el diseño nuevo: Figma 3153:554 (clon de la OPCIÓN A 3094:357 que usa la app, con colores de marca morado, sobre el inicio modo Sales Mix; sin "Mixed products? Detect for me" porque eso es solo para Bulk) y 3153:672 (producto nuevo: Brand + Product, Save & continue en degradado de marca). En el flujo: Start Sales Mix → What are you promoting? → Sales Mix (producto ya puesto). Video Flujo_SalesMix_completo actualizado. Solo diseño.
- Modo Create (Single, Bulk, Combine) en el diseño nuevo. Igual que la app hoy: Record / Upload; Upload → What are you promoting? (en Bulk sale "Mixed products? Detect for me") → galería Recents con Single / Bulk / Combine abajo. Figma: 3155:560 Inicio · modo Create (chip Editing with Create, Single, bulk & combined, Record y Upload), 3155:646 / 3155:692 / 3155:738 Galería Single / Bulk / Combine en colores de marca (clon de 3015:6195; Single = 1 video ✓ Create 1 cut, Bulk = ✓ en cada uno Create 2 cuts, Combine = números 1 2 Combine 2 clips). Solo diseño.
- PO: Single, Bulk y Combine van en el menú como tarjetas propias, junto a Sales Mix y los demás. Figma 3157:2 "Create with v6 · 8 tarjetas" (clon de v5 3134:548): Single, Bulk, Combine, B-roll, Sales Mix, Voiceover, Week Plan, Shop board, tarjetas 169x150. Faltan las animaciones de Selly para Single, Bulk y Combine (no hay videos todavía). Solo diseño.
- PO: Create es UN solo cuadro. Figma 3159:55 "Create with v7" (clon de v5 3134:548, 6 tarjetas): la tarjeta Create ahora muestra 3 chips Single / Bulk / Combine debajo del título. La v6 de 8 tarjetas (3157:2) y la prueba 3159:2 quedan como descartadas (no se borraron). Solo diseño.
- Tarjeta Create: imagen nueva con Selly en modo selfie (pantalla hacia ella, cámaras hacia nosotros), job ec7251ca/d79c2d69 (4 créditos), elegida por PO. Se quitó el logo de la marca del celular. Archivo selly_mode_create_v2.png (para subir a R2). Solo diseño.
- PO: Single / Bulk / Combine funcionan igual que hoy en la app (se eligen en la galería; los chips de la tarjeta Create son informativos). Antes de la galería sube "What are you promoting?" (producto y marca). Figma 3160:2: esa hoja sobre el inicio modo Create, con "Mixed products? Detect for me" para Bulk. Video Flujo_Create_completo.mp4 (inicio → Create → menú → Create → Upload → producto → galería Combine). Las cadenas ahora muestran los chips Single · Bulk · Combine en la tarjeta Create. Solo diseño.
- Video del modo Create aprobado por PO (Higgsfield e5f0c6ba, Seedance 2.0, 8 s, 96 créditos): selfie con el carrito del logo lleno de artículos y burbujas Um... / ... / Oops! / Again!; línea de tiempo con cortes SILENCE y MISTAKE; final CLEAN CUT con guiño. Va en la tarjeta Create y en su cadena. Antes se hicieron cb50432e y 1182ca91 (84 c/u) sin burbujas. Falta que PO pegue el archivo para armar la cadena y subirlo a R2. Solo diseño.
- Cadena Create con el video nuevo (Higgsfield e5f0c6ba, archivo del PO): Cadena_Create_Create.mp4 y Flujo_Create_completo.mp4 actualizados. Solo diseño.
- Pantalla de arranque (splash) nueva, 2 opciones en video (preview en scratchpad): A = carrito arriba, CutSell.ai abajo y 3 puntos de carga morado→azul; B = el carrito llega rápido de izquierda a derecha con líneas de velocidad, frena con un rebote encima de CutSell.ai y salen los 3 puntos. Hoy la app muestra el logo viejo de la bolsa con un aro. Falta que PO elija. Solo diseño.
- Nota PO: la cámara actual de la app es la de la foto del 2 dic (Flip, Flash, Grid, Mirror, Auto-pause, Clon BETA, Script; + B-roll; 10m / 60s / 3m; Upload abajo a la izquierda). Clon ya funciona en la app (CloneViews.swift; Figma 3015:1016 a 3015:1098: inicio, grabar, vista previa, procesando, resultado, falló).
- PO eligió el arranque opción B (el carrito llega rápido y frena encima de CutSell.ai, 3 puntos). Figma 3162:216 "Arranque v2 · opción B" (lugares para cart_cut.png y la palabra CutSell.ai; la animación está en Splash_B_carrito_llega.mp4). Solo diseño.
- Clon en los dos lugares (PO): sigue como botón Clon BETA en la cámara y además es tarjeta en el menú. Figma 3162:169 "Create with v8" (v7 + tarjeta ancha Clon BETA abajo). Pantallas de Clon en colores de marca: 3162:2 inicio, 3162:26 grabar, 3162:39 vista previa, 3162:48 procesando, 3162:70 resultado, 3162:79 falló (clones de 3015:1016..1098; el círculo de procesando aún tiene el logo viejo de la bolsa). Video de Selly con sus clones en Higgsfield 28eb22f2 (84 créditos). Solo diseño.
- Video Clon aprobado por PO (Higgsfield 28eb22f2): Selly + trípode, aparecen 2 y 3 clones, saludan y guiñan. Imagen de tarjeta selly_mode_clon.png (sacada del video, sin créditos). Menú de las cadenas ahora con 7 tarjetas (6 + Clon BETA ancha abajo). Cadena_Create_Clon.mp4 y se rehicieron las demás cadenas con el menú nuevo. Solo diseño.
- Archivos de diseño subidos (PO pidió que Claude los suba). El almacenamiento de la app es AWS S3 (no R2): bucket script2clipshop-video-automatedretailservices, carpeta cutsell/design-assets/2026-12-02/ (privado). 19 archivos: selly_home_v2.mp4, selly_home_final.png, cutsell_logo_white3d.png, selly_mode_{create,broll,salesmix,voiceover,weekplan,shopboard,clon}.mp4, card_{create,broll,salesmix,voiceover,weekplan,shopboard,clon}.png, splash_cart.png, splash_cutsell_word.png. Tamaños verificados igual que los locales. Quedó un _test.txt (5 bytes) de prueba; no se borró (falta permiso). Copia también en la Mac: Movies/CutSell_R2. Sin llaves leídas (URLs firmadas de AWS de 15 min).
- Archivos de diseño ya en Cloudflare R2: bucket cutsell-videos, carpeta assets/design/v1/ (19 archivos, mismos tamaños que los originales; la copia comprueba los 19). Se copiaron dentro de Modal con el secreto cutsell-worker (FALLBACK_* = AWS S3 de origen, AWS_* + endpoint = R2) desde el workflow .github/workflows/cutsell-design-upload.yml en la rama probe/design-upload (run 46992806709). Sin llaves leídas ni impresas, sin videos en el repo, nada borrado. La copia en AWS S3 cutsell/design-assets/2026-12-02/ sigue ahí.
- Figma ordenado: página nueva "📱 Diseño nuevo · 2 dic (orden del flujo)" con las versiones aprobadas en orden: 1 Arranque, 2 Inicio, 3 Menú Create with (7 modos), 4 Create, 5 Sales Mix, 6 Week Plan, 7 Shop board, 8 Clon, 9 Edits, 10 Profile, 11 Match (por diseñar). Son clones; las páginas viejas quedan igual. Barra de abajo nueva (PO): Create / Edits / Match / Profile. Se quitan Shop boards y Plan de la barra (están en el menú Create) y el círculo de Profile de arriba. Nombre del botón nuevo elegido por PO: Match (auto-editor que copia el estilo de edición de un video por link). Solo diseño.
- Revisión de colores en la página "📱 Diseño nuevo · 2 dic" (28 pantallas). Regla: acción principal = degradado #8C4DFF→#2E7AFF; acento (links, íconos activos, seleccionado, SOON) = #7A5CFF; borde seleccionado = #8C4DFF; grabar y errores = un solo rojo #F23468; éxito / listo / UPDATED = verde #1EBE6E; colores de partes de Sales Mix (rosado, azul, morado, verde) se quedan a propósito. Se cambiaron: 57 azules viejos #1769FF, degradados azules viejos (#2F7BFF→#0A55F0, #8C4DFF→#4F6BFF, #1769FF→#7C3AED→#FF21D7), 32 sombras azules/cian, verdes #33D98C/#0F9678, rojos #FF2E5E/#E5484D, morados #5B3FE0/#6B47FF, bordes cian del ✓. Edits y Profile ahora con la barra nueva; se quitó el círculo S de arriba también en los fondos de las hojas.
- Pendiente de color: el logo viejo de la bolsa sigue en Edits, Profile y Clon procesando (hay que poner el carrito; subir imágenes a Figma está bloqueado, PO arrastra splash_cart.png). Solo diseño.
- Servidor (OK de PO): nueva ruta `GET /v1/design/manifest` (cutsell_app/asset_routes.py + 2 pruebas). Firma por 6 h solo los mp4/png de R2 `assets/design/v1/`; pide sesión (401 sin sesión). Subido a feat/simple-engine-v1 en bc6ae46f y desplegado en Render cutsell-api (en vivo).
- App (rama feature/shop-board, PO: "al testflight"):
  - Arranque opción B (SplashCartView: el carrito llega rápido y frena sobre CutSell.ai, 3 puntos; respeta Reducir movimiento).
  - Barra nueva Create · Edits · Match · Profile; Match = pantalla "Coming soon"; tocar Create estando en Create abre el menú.
  - Inicio nuevo (HomeV2View): degradado de marca, logo, saludo por la hora, video de Selly bajado de R2 por el manifest (DesignAssetStore, guardado en el iPhone), botones por modo (Sales Mix = "Start Sales Mix", Week Plan = "Plan my week", Shop board = "Make a board", el resto Record/Upload).
  - Menú "Create with" con 7 modos (6 tarjetas + Clon ancha); Create con chips Single · Bulk · Combine.
  - Colores de marca en toda la interfaz (Theme + barrido de ~110 colores fijos: azul viejo → #7A5CFF/#8C4DFF, rojo → #F23468, verde → #1EBE6E). No se tocaron colores de subtítulos ni plantillas de boards (son contenido).
  - Logo del carrito en lugar de la bolsa (BrandLogo, BrandIcon, aviso "Your cut is ready").
  - Sales Mix nuevo (Figma 5 · Sales Mix): página clara, encabezado con Selly, colores por parte (Hook rosado, Body azul, Benefit morado, CTA verde), hoja Record/Upload, cámara de la parte (pasos arriba, tarjeta de idea, "1 Hook · clip 3", 10m/60s/3m del color de la parte), "Selly is mixing your videos" y "Your mixes" (tocar uno lo abre).
  - Textos en español para todo lo nuevo.
- TestFlight: build 117 subido y VALID (run 47006585684, rama testflight/request desde feature/shop-board). Assessment en docs/design-audit/build-117/.
- Prueba de la PO en el iPhone (build 117), 3 errores: (1) los videos de Selly se veían como una caja con su propio fondo (degradado y burbujas), sin mezclarse con el fondo de la app; (2) el video del inicio tardaba en blanco, se reproducía una vez y desaparecía (el AVPlayerLooper creado al final del intro no volvía a reproducir); (3) "Combine" se cortaba en la tarjeta Create en un iPhone de 393 pt. Arreglos: SellyKey quita el fondo fila por fila (color de los bordes, umbral 10 y rampa 30, igual que los videos de diseño aprobados) con filtros de Core Image y dibuja en una capa transparente; bucle propio (al terminar vuelve al inicio del bucle); la imagen fija de Selly se ve mientras llega el video; bordes suaves en lugar del círculo; chips de Create más apretados si no caben. Prueba nueva: SellyKeyTests.
- PO: en Shop board el board solo ("My winter faves" con la ropa) va sobre el fondo de la app; solo es blanco cuando Selly lo tiene en la mano. Nuevo video selly_mode_shopboard_v4.mp4 (1.17 s a 5.0 s: el blanco del board y las sombras grises de los artículos pasan al color del fondo, y la app lo quita; el título "My winter faves" va en blanco (negro solo en el board con Selly); quitadas también las líneas de los bordes del board; v2 y v3 quedaron en R2 sin uso). Subido a S3 cutsell/design-assets/2026-12-02/ y copiado a R2 assets/design/v1/ (22 archivos; el original queda, nada borrado). La app usa el _v4.
- PO: Clon no lleva Upload (se graba solo con la cámara de CutSell.ai). En el inicio modo Clon solo sale Record, y abre la cámara directo en Clon.
- TestFlight: build 118 VALID (run 47019634201) con los arreglos de la prueba en iPhone; todas las pruebas pasan (el 117 salió con una prueba vieja de la barra fallando). Assessment en docs/design-audit/build-118/.
- PO (show del inicio, sin modo elegido): selfie de Selly 7 s → burbujas "Hi, I'm Selly 👋" / "What are we selling today?" → (cuando exista el video selly_home_run.mp4) Selly se va corriendo con el carrito a la derecha y entra por la izquierda → selfie 7 s → video de cada modo, uno por uno, con su nombre → vuelve a empezar. Se para al elegir un modo. Burbujas y rotación hechas en la app (sin costo); el video de correr espera OK de PO (96 créditos Higgsfield).
- 3 dic, PO: el jean se veía transparente (su azul se parecía al del fondo y la app lo quitaba en parte). Nuevo selly_mode_shopboard_v5.mp4: en el tramo de la ropa sola el jean pasa a azul marino (misma textura) y se limpia una marca en el borde derecho. S3 + R2 (23 archivos, nada borrado). La app usa el _v5. En el board blanco del final (en la mano de Selly) el jean queda como estaba (pregunta abierta a PO).
- 3 dic, video nuevo de Selly corriendo con el carrito (Higgsfield Seedance 2.0, 8 s, 1080p, 96 créditos, OK de PO; job f198b2cd). No se pudo bajar: el proxy bloquea el dominio de Higgsfield; espera a que PO lo pegue o permita el dominio.
- 3 dic, PO: botón Home en la barra, en el medio entre Edits y Match (barra: Create · Edits · Home · Match · Profile). Lleva a la pantalla inicial (Selly, sin modo elegido; vuelve el show). En el inicio se ilumina Home; con un modo elegido se ilumina Create. Ícono WITabHome (casita, mismo trazo). Prueba nueva testHomeClearsTheModeAndClosesTheMenu.
- 3 dic, PO: el logo de arriba (Profile, Edits…) no era el de la marca (letras planas que no hacían juego con el carrito). Ahora LogoCart es el logo que dio PO (carrito brillante + "CutSell.ai" negro 3D, fondo transparente); el arranque usa sus dos partes (SplashCart = carrito, SplashWord = letras) para que todo haga juego. El logo blanco 3D del inicio no cambia.
- 3 dic, PO: ícono de la app (el que sale en las notificaciones y en la pantalla del iPhone): carrito de la marca con la etiqueta $ sobre fondo azul-morado de marca (PO eligió la opción 1 de 2; la opción de fondo negro se perdía en tamaño chico). 1024×1024, sin transparencia.
- 3 dic: el primer video de correr (job f198b2cd) salió con el carrito vacío; PO dio OK a un segundo intento (96 créditos más, total 192). Segundo intento (job f5680298) con la imagen de Selly y el carrito lleno como cuadro inicial y final: correcto (carrito lleno, sale a la derecha, entra por la izquierda, frena, termina en la pose de la selfie). Guardado como selly_home_run.mp4 en S3 y R2 (24 archivos); la app ya lo busca con ese nombre.
- Ruta nueva para bajar resultados de Higgsfield (el proxy bloquea su CDN): workflow probe/fetch-media (Modal baja el archivo a S3 privado; solo acepta el CDN de Higgsfield). Para subir imágenes a Higgsfield: S3 con URL firmada + media_import_url.
- TestFlight: build 119 VALID (run 47153520515): show del inicio con Selly corriendo, botón Home, jean azul marino, logo de la marca, ícono nuevo. Assessment en docs/design-audit/build-119/.
- 3 dic, PO en build 119: "hoyos" en el jean (y puntos azules en las botas). Medido en la captura: en esos puntos se ve el fondo de la app (96,101,246) justo donde el jean tiene el mismo brillo que el fondo aunque otro color. En el iPhone, la cadena de filtros de Core Image (diferencia + máximo) se portaba como una comparación de brillo. Arreglo: un kernel pequeño de Core Image que hace exactamente la llave de diseño (máximo de |R-R'|,|G-G'|,|B-B'| contra el fondo de la fila, rampa 10-40); la cadena vieja queda solo como respaldo. Prueba nueva testSameBrightnessOtherColourStays (jean y cuero con el brillo del fondo quedan sólidos).
- 3 dic, PO: "sombras de movimiento" en el video del carrito. Causa: la llave lee el fondo de cada fila en las orillas izquierda/derecha; cuando Selly sale o entra por la orilla, esas filas leían a Selly como fondo y quedaban franjas. selly_home_run_v2.mp4: fondo limpio (mediana de todo el video), solo Selly + carrito + polvo, y una franja de fondo limpio de 28 px en las dos orillas. S3 + R2 (25 archivos, nada borrado). La app usa el _v2.
- 3 dic, PO: logo nuevo (carrito con 3 cuadros de película, igual que el ícono de la app) en encabezados (LogoCart) y arranque (SplashCart + SplashWord). Fondo blanco quitado solo por fuera (los brillos blancos de adentro se quedan).
- 3 dic, DEPLOY con OK de PO — sonidos Typing 2 (human_vel-002), Typing 3 (human_vel-004), Typing 4 (generated-007_irregular) del Keyboard Soundpack (CC0): 3 s y el archivo completo al estirar (8.25 / 6.25 / 6.5 s), a -16 LUFS. R2 assets/sfx/v1/: 6 archivos nuevos añadidos, los 6 viejos sin tocar, lista vieja guardada como manifest_until_2026-12-03.json (run 47176168338). Servidor feat/simple-engine-v1 → ce4eb41c (lista oficial de 12 + pruebas): worker de Modal desplegado por su workflow (47176672736) y API de Render en vivo (dep-dc8rfvnlk1mc73965kdg). App: botones Typing 2, 3, 4 en el panel de sonidos (prueba SfxTypingTests).
- 3 dic, PO en build 120: Clon se quedó en 14-16 % y luego "We couldn't create your clones", y la piel cambia entre tomas ("uno sale marrón"). (1) Home sigue viva debajo de las pantallas completas (Clon, cámara…) y su video de Selly seguía decodificando y quitando el fondo, compitiendo con el render de Clon por la GPU y la memoria (regresión de esta semana): ahora el video se pausa cuando no está realmente en pantalla. El render de Clon además para en cuanto el escritor falla y anota el error (dominio/código) en el diagnóstico. (2) El ajuste de luz entre tomas medía el promedio de TODO el cuadro (cambia según dónde está la persona) y empujaba la piel; ahora mide solo el fondo (la persona recortada con su máscara) y el ajuste es más suave (0.9–1.12); sin máscara no corrige.
- 3 dic, PO (foto de Clon grabando, iPhone 15): la persona en vivo se ve más cálida/marrón que el clon. La cámara frontal grababa en color amplio (P3) y con HDR posible: la vista en vivo mostraba P3 y las tomas se guardaban y dibujaban como sRGB. Ahora Clon frontal graba en sRGB sin HDR (automaticallyConfiguresCaptureDeviceForWideColor = false, activeColorSpace = .sRGB, HDR apagado) y Clon AR con videoHDRAllowed = false. El reporte de diagnóstico del build 121 no tenía eventos de Clon (el registro del error llega en el 122).
- 3 dic: la prueba de unidad de los arreglos de Clon decía "TEST EXECUTE FAILED" con 0 fallas; el workflow ahora muestra el final del registro cuando eso pasa. El siguiente intento (run 47200704744) pasó completo: era la máquina de GitHub, no el código.
- 3 dic, PO aprobó el menú v9 y Batch and Plan (Figma 3167:2 y 3169:71 / 3169:149, sección 6):
  - Menú v9: tarjeta grande "Clean Cut" con START HERE arriba; abajo 6 tarjetas en orden alfabético (B-roll, Batch and Plan, Clone, Sales Mix, Shop board, Voiceover); Voiceover al final y atenuada (SOON); solo NEW (Sales Mix) y BETA (Clone); sin chips Single · Bulk · Combine (frase corta). Nombres: Create → Clean Cut, Week Plan → Batch and Plan, Clon → Clone.
  - Batch and Plan (PO: "debe dar la opción de single a multiple"; sin "3+"; límite 10 como Cut.ai): selector Single video | Multiple, botón "Start batch" / "Upload one video", frase corta y 3 pasos (elige, deja CutSell abierto mientras sube, ciérralo y Selly te avisa). La galería solo deja el tipo elegido: Single = 1 video; Multiple = 2 a 10. Los videos van como un grupo (aunque sea 1); al terminar, el aviso dice "Plan week" y abre Plan my week con esos videos ya elegidos.
  - Prueba nueva MenuV9BatchPlanTests. Capturas: create_menu, batch_plan, batch_plan_single.
- TestFlight: build 122 VALID (run 47214521869, commit 6528c345): arreglos de Clon + menú v9 + Batch and Plan. Assessment en docs/design-audit/build-122/.
- 3 dic, PO: logos nuevos de la marca (carrito con película y etiqueta $): ícono de la app (fondo azul), LogoCart (horizontal, fondo quitado también dentro de la "e" y la "a"), SplashCart + SplashWord (del logo vertical). El logo blanco del Inicio queda igual (pregunta abierta a PO: letras negras no se ven sobre morado).
- 3 dic, PO: Clon sigue "Creating… %" y luego "We couldn't create your clones" (se procesa dentro del iPhone, no en el servidor). Causas encontradas en CloneRender: (1) el ciclo de cuadros no liberaba memoria (sin autorelease pool por cuadro: imágenes, buffers y muestras se acumulaban hasta que iOS paraba el escritor); (2) el escritor intercala audio y video y el código esperaba uno sin alimentar el otro (podía quedarse esperando para siempre). Arreglo: un autorelease pool por cuadro (también en el clon en vivo), mientras el video no entra se alimenta el audio y viceversa, y si nada avanza en 20 s sale con error "stalled" anotado. El diagnóstico ahora anota el error de abajo (underlying) y si un lector de la toma se cortó antes. Prueba nueva CloneRenderEndToEndTests (dos tomas con sonido de principio a fin).
- TestFlight: build 123 VALID (run 47235710871, commit 9f0ba68b, PO: "sube el resto"): build 122 + ícono y logos nuevos. SIN los cambios de Clon (siguen en arreglo).
- 3 dic, Clon de principio a fin (prueba nueva CloneRenderEndToEndTests, primera vez que se prueba el render completo): se traba. Con el escritor nuevo (el escritor pide imagen y sonido cada uno en su cola, autorelease pool por cuadro, vigilante de 30 s) el diagnóstico dice: sonido terminado, video parado en el cuadro 8 de 45 (el codificador HEVC deja de aceptar). Cambio a H.264 (sin reordenar cuadros) y registro del tiempo de los primeros cuadros; prueba corriendo. Clon NO estaba probado de principio a fin antes de hoy.
- 3 dic, Clon con H.264: la prueba de principio a fin PASA (2 tomas de 1.5 s con sonido; 45 cuadros, 33 % → 66 % → listo; en el simulador ~2.5 s por cuadro porque no hay GPU). La causa del atasco era el codificador HEVC (dejaba de aceptar cuadros). La corrida falló solo por una prueba vieja de fotos de Shop board que se pasó de 1 minuto (máquina lenta).
- TestFlight: build 124 VALID (run 47239360959, commit c796150a, PO: "ese lo subes después"): build 123 + arreglo de Clon (H.264, el escritor pide imagen y sonido por separado, autorelease pool por cuadro, vigilante de 30 s con registro). Falta: PO prueba Clon en el iPhone.
- 3 dic, PO: transparencias en el cuerpo de Selly en el video del inicio y en el de correr con el carrito. Causa en el de correr (v2): el fondo limpio se sacó con la mediana de TODOS los cuadros y Selly está quieta al principio y al final, así que su cuerpo quedó en el "fondo" y la limpieza le pintó mordidas de color de fondo (y huecos en el tenis y bajo el carrito). v3: el fondo sale solo de los cuadros 64-95 (Selly fuera de cuadro). En los dos videos, los huecos pequeños encerrados (letras de las burbujas "Hello!/¡Hola!/Bonjour!", espacios entre productos) se oscurecen para que la app no los vuelva transparentes; los espacios grandes (entre brazo y cuerpo) siguen siendo fondo. selly_home_v3.mp4 y selly_home_run_v3.mp4: S3 + R2 (27 archivos, run 47242172504, nada borrado). La app usa los v3.
- TestFlight: build 125 (run 47243649752, commit 3026d4f1, PO: "si"): build 124 + videos de Selly v3.
- 3 dic, PO (captura): con Script prendido la cámara se veía negra, Flip/Flash abajo y el botón de grabar fuera de la pantalla. Causa: la columna de botones se baja bajo el recuadro del script con un desplazamiento calculado desde la posición de la misma columna; al bajarla la pantalla crecía y el cálculo daba más (crecía sin fin). Arreglo: la posición se mide solo sin desplazamiento, el desplazamiento tiene tope de 200 pt y la columna se desliza si no cabe. Captura nueva camera_script.
- TestFlight: build 126 (run 47247794631, commit d686a924, PO: "si"): build 125 + arreglo de la cámara con Script.
- 4 dic, PO (captura de Clon con script movido abajo): la sombra del script iba desde arriba hasta debajo del texto, así que con el texto abajo se oscurecía casi toda la cámara. Ahora, si el texto está abajo (y > 160), la sombra es solo una franja alrededor del texto.
- 4 dic, PO: "la cámara ni me deja grabar ni editar las letras". (1) El texto del script se podía arrastrar hasta y 700 y quedaba encima del botón de grabar; ahora el fondo máximo es 560 y un marco guardado más abajo vuelve al de siempre. (2) En el texto del script, la zona que recibe toques (contentShape/tap/arrastre) estaba puesta después del offset: no seguía al texto (se quedaba arriba a la izquierda, sobre el botón de cerrar) y el texto no respondía. Ahora se pone antes del offset; igual en las esquinas para cambiar tamaño.
- TestFlight: build 127 (run 47364564293, commit 05d15e43, PO: "si"): build 126 + tres arreglos del Script en la cámara (límite abajo, zona de toque con el texto, sombra en franja). Pruebas: todo pasa menos ShopWearItVideo (tiempo de la máquina, ya conocido).
- 4 dic, PO: "si hay falla se pierde el video; debería mandarse a la galería del celular". Ya se guardaba en Fotos cada grabación que terminaba bien (desde el 20 nov). Huecos cerrados: (1) cuando iOS termina la grabación "con error" pero el archivo quedó bien (límite de tiempo o espacio, llamada, app al fondo: AVErrorRecordingSuccessfullyFinishedKey), ahora es una grabación normal; si el archivo existe pero no terminó bien, igual se copia a Fotos; (2) Auto-pause: si cortar las pausas falla se usa la grabación entera (antes se perdía), y si parar falla se copia a Fotos lo que se grabó; (3) Clon: el video final se guarda en Fotos y, si falla el armado, cada toma se copia a Fotos y el mensaje lo dice.
- 4 dic, PO: color de las personas en Clon "nada que ver" con lo grabado. El ajuste de luz entre tomas usaba un factor distinto por color (rojo, verde, azul hasta ±12 %), lo que tiñe la piel. Ahora es un solo factor de brillo para los tres colores, máximo ±5 % (exposición y balance de blancos ya se bloquean entre tomas). Pendiente: capturas del PO (toma vs resultado) para confirmar.
- 4 dic, PO: en Edit, Clon llega como una sola línea; quiere una línea por clon para editar cada parte. Requiere videos de cada clon con fondo transparente y que el motor de render del servidor los acepte como capas. Pendiente diseño en Figma y OK del PO.
- 4 dic, PO mandó un Clon terminado (9 s, 2 personas, con subtítulos): Clon YA FUNCIONA de principio a fin en el iPhone. Se ve un brillo blanco alrededor del clon (mano, lata, sudadera): el borde suave de la máscara salía hacia afuera y traía pared. Ahora la máscara se encoge un poco antes de suavizar. Diferencia de tono entre las dos: la de la derecha más clara (pendiente ver con el factor de brillo único).
- TestFlight: build 128 (run 47384635509, commit f3a58d11, PO: "si"): build 127 + videos que no se pierden (Fotos), Clon con un solo factor de brillo y borde sin halo. Pruebas: todas pasan (run 47377591214).
- TestFlight: build 128 VALID (la primera vez GitHub no consiguió Mac; segundo intento OK).
- 4 dic, Figma: Clon en Edit con una línea por clon (3173:721) y Clone 1 seleccionado (3173:807: Muted, Hide, Front, Position fija, Edge, Delete). Espera OK del PO; necesita servidor (capas transparentes) + app.
- 4 dic, PO: "ok" (opción 1: Clon no pasa por el corte automático). Hecho en ramas, SIN publicar:
  - Servidor (rama `feat/clone-layers`, commit f60ffa88; NO desplegado): `POST /v1/clones/jobs` y `clone_job`. El fondo (la última toma, con su voz) es un clip entero. Cada clon es su propia línea de video encima, a pantalla completa, con su voz y con `matte = side_by_side` (el archivo trae la imagen a la izquierda y la silueta blanca a la derecha; el render solo dibuja a la persona). Los subtítulos salen de todas las voces mezcladas. `/v1/capabilities` dice `clone_layers`. 8 pruebas nuevas pasan; las 207 de capas del editor siguen pasando.
  - App (feature/shop-board, commit 6c6b7c6e): al tocar "Use this video" con 2 o más tomas y si el servidor lo acepta, arma el fondo y un archivo por clon (`CloneLayers`), sube todo y pide `/v1/clones/jobs`. Si algo falla, manda el video plano de siempre. En Edit cada clon se llama "Clone 1", "Clone 2"; se ve solo la persona (`MatteSyncedVideo`). En su panel, "Position: se queda donde lo grabaste" (no se puede mover ni cambiar Fill).
  - Falta: el OK del PO para desplegar el servidor (Render + worker) y para TestFlight. Sin el servidor nuevo, la app sigue mandando el video plano como hoy.
- 4 dic 14:08 ET, PO: "ok". DEPLOY: `feat/simple-engine-v1` → `c8734f86` (Clon en capas sobre los sonidos Typing del 3 dic). Worker de Modal desplegado por su workflow (run 47404782768) y API de Render en vivo (`dep-dc9gv7i9lscs739cuql0`).
- TestFlight: build 129 (run 47405134265, commit 8d0c41cb) VALID: build 128 + Clon en capas (una línea por clon en Edit). Pruebas: 161, todas pasan (run 47398820519). Pendiente: el PO prueba un Clon real y mira Edit.
- 4 dic, PO: "la piel se pone roja y oscura; es completamente diferente a lo grabado". CAUSA (prueba CloneColorTests): las imágenes de Clon se escribían sin manejo de color (colorSpace nil): la luz interna "lineal" de Core Image entraba al video como luz normal. Piel (200,150,120) salía (158,90,58). Primer arreglo (escribir en BT.709) dejó la piel un poco más clara (208,165,139): leía en un espacio y escribía en otro. Arreglo final: se escribe en el MISMO espacio de color en que se leyó la toma (CoreMedia 709) y el archivo lleva la etiqueta BT.709: sale (200,150,120), igual. Aplica a Clon normal y a las capas.
- 4 dic, PO: en Edit el clon no se podía mover (quedaba pegado al segundo 0): la línea dura lo mismo que el video y "que quepa entera" la dejaba en 0. Ahora un clon se puede mover más tarde; su final se corta donde termina el video.
- 4 dic, PO pidió Split (pantalla dividida, 2/3/4 partes). Diseño en Figma: Split v1 inicio (3176:75) y grabar parte 2 de 2 (3176:122). PO: "dejémoslo para después". Sin código.
- 4 dic, PO mandó video de una app ("Advanced edit": chat + video + referencia, "Matching the reference"). Es nuestro Match. Propuesta explicada (receta de estilo de la referencia con Claude + nuestras herramientas); referencia desde Fotos (el link de TikTok/IG va contra sus reglas). Sin diseño ni código; costo por uso a confirmar con el PO.
- TestFlight: build 130 (run 47441949287, commit 855d7c0e, PO: "ok"): build 129 + color de Clon igual a lo grabado + mover el clon en Edit. Pruebas (run 47437293260): la de color pasa exacta; falló solo SellyKeyTests por tiempo (29 s antes, más de 60 s en esta máquina; no se tocó ese código).
- TestFlight: build 130 VALID (23:02 UTC). Pendiente: el PO prueba color y mover el clon en el iPhone.
- Pendiente: diseñar Match; el editor de un video de la Mix con su cadena Hook → Body → Benefit → CTA (Figma 3163:1229) todavía abre el editor normal; en el simulador sin sesión no salen los videos de Selly (el manifest pide sesión).

## Pendiente · Xcode 27 antes de abril 2027

- Apple (correo del build 109, ITMS-90725): la app se compiló con el iOS 26.2 SDK; desde **abril 2027** hay que subir
  con el **iOS 27 SDK (Xcode 27)**. Xcode 27 ya salió (junio/septiembre 2026; hay 27.1 y 27.2). Nuestros builds corren
  en `macos-15-intel`, que trae como máximo Xcode 26.3. Arreglo: correr el build en una máquina de GitHub que traiga
  Xcode 27 y probar que compila (sin costo extra). No urge para TestFlight hoy; obligatorio antes de abril 2027.
- 26 nov, prueba (rama `probe/xcode27`, sin subir nada): las Mac gratis de GitHub todavía **no traen Xcode 27**.
  `macos-26` y `macos-latest` llegan hasta Xcode 26.6; `macos-27` no existe aún (se queda en cola); las Mac grandes
  (`-xlarge`) son de pago: se canceló al instante, 0 minutos cobrados. Siguiente paso: repetir la prueba cuando GitHub
  agregue Xcode 27 (`.github/workflows/cutsell-ios-xcode27-check.yml` en esa rama, solo empujar a `probe/xcode27`).

## Build 116

- **Fecha:** 27 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `f2ddb316` · Pedido por la PO (eligió la opción A, "si", 09:04).
- **Qué cambia:** ícono = el carrito de la build 115 (fondo blanco, play al 68 %) inclinado hacia adelante como letra cursiva para dar sensación de rapidez; ruedas en el piso, sin rayas. Nada más.

## Build 115

- **Fecha:** 27 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `9229aa80` · Pedido por la PO ("Perfecto ahora súbelo a testflight", 06:38).
- **Qué cambia:** ícono = el mismo carrito neón de la build 114, ahora sobre fondo blanco con un resplandor azul/morado suave, puntos de la cinta blancos, pantalla negra y el play al 68 % de su tamaño. Nada más.

## Build 114

- **Fecha:** 27 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `ddcd4c0a` · Pedido por la PO ("quítale el tag y usa esta").
- **Qué cambia:** ícono = carrito neón azul/morado con el play blanco, sin la etiqueta rosada ni el aro; centrado al 80 % sobre negro. Nada más.

## Build 113

- **Fecha:** 27 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `6c040e6b` · Pedido por la PO ("80", 05:35).
- **Qué cambia:** ícono = carrito plateado al 80 %, centrado sobre negro. Nada más.

## Build 112

- **Fecha:** 27 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `52912b52` · Pedido por la PO ("cambia el icono en
  el testflight por este", 03:48).
- **Qué cambia:** ícono = carrito plateado más grande y centrado (imagen de la PO). Nada más.

## Build 111

- **Fecha:** 26 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `8bdecb1a` · Pedido por la PO ("si", 21:31).
- **Qué cambia:** (1) ícono = carrito plateado sobre negro sin la etiqueta $; (2) el número rojo del ícono (44) se
  borra al abrir la app.
- **Pruebas:** 147 pruebas de la app, 0 fallas (CI `45928757602`, verde).

## Build 110

- **Fecha:** 26 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `4854519e` · Pedido por la PO ("este es el icono
  para subir en el nuevo testflight", 20:22).
- **Qué cambia:** ícono = carrito plateado sobre negro con brillo azul-morado (imagen de la PO). Nada más.

## Build 109

- **Fecha:** 26 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `ec1c848c` · Pedido por la PO ("coloca esto… para el
  testflight, cámbialo con el que tenemos actual", 16:39).
- **Qué cambia:** ícono de la app = carrito con video (fondo blanco, brillo morado, pantalla azul). También lleva lo
  de la rama desde el 108 (ninguna pantalla nueva: el inicio con mascota sigue en propuesta en Figma).

## Build 108

- **Fecha:** 21 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `4afdb0b9` · Pedido por la PO ("si", 19:25).
- **Qué cambia:** arrastrando la línea negra al borde (sin play) las pistas se corren solas hasta el final; en play
  las pistas se corren suave (sin saltos de bloque).
- **Pruebas:** 147 pruebas de la app, 0 fallas (CI `44960101333`); dedo de prueba en el simulador PASS (`44960102712`).

## Build 107

- **Fecha:** 21 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `cad63698` · Pedido por la PO ("ok", 16:36).
- **Qué cambia:** (1) la línea de reproducción del editor avanza sola y se arrastra con el dedo (Figma 14d
  `3092:648`); (2) "What are you promoting?" opción A, un toque (Figma `3094:357`); (3) las hojas de abajo se cierran
  al bajarlas.
- **Pruebas:** 145 pruebas de la app, 0 fallas (CI `44951261239`); prueba con dedo en el simulador PASS (`44951264262`).

## Build 106

- **Fecha:** 21 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `026083bd` · Pedido por la PO ("subelo", 09:19).
- **Qué cambia:** en la línea de tiempo, una foto o video encima muestra su imagen real (cuadros del video) con el
  nombre en una etiqueta pequeña (Figma 14c `3090:733`); antes era una barra azul sólida.
- **Pruebas:** 133 pruebas de la app, 0 fallas (CI `44858674205`); captura del simulador igual a Figma.

## Build 105

- **Fecha:** 20 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `5cdeb1dd` · Pedido por la PO ("si", 18:53).
- **Qué cambia:** en el editor, un video encima (B-roll) se reproduce como video de verdad al mismo tiempo que el
  corte (antes eran fotos sueltas, máximo 5 por segundo: se veía lento); usa primero la copia de este iPhone.
- **Pruebas:** 133 pruebas de la app, 0 fallas (CI `44828271491`).

## Build 104

- **Fecha:** 20 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `e29f910a` · Pedido por la PO ("ok", 14:22).
- **Qué cambia:** cada clip grabado con la cámara de CutSell se guarda también en Fotos y queda como original del corte
  (la restauración funciona); Mirror viene prendido por defecto en la selfie (imagen real, letras legibles).
  Servidor en vivo con el mismo pedido: `9e52489` ("no está" se recuerda 20 s; el B-roll aparece al terminar de subir).
- **Pruebas:** 129 pruebas de la app, 0 fallas (CI `44783248573`); servidor 1342 pruebas, 0 fallas.

## Build 103

- **Fecha:** 19 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `87f89f57` · Pedido por la PO ("ok", 18:06).
- **Qué cambia:** la vista previa del editor gira cada clip con el giro de su propio video (antes todos con el del
  primero: clips de lado). Sirve también para la prueba de B-roll que la PO va a grabar (revisar el trabajo en vivo).
- **Pruebas:** 126 pruebas de la app, 0 fallas.

## Build 102

- **Fecha:** 19 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `c5066c9b` · Pedido por la PO ("ok si", 16:59).
- **Qué cambia:** la papelera sale debajo del board, afuera del recuadro (Figma S4t-A/B); Add products con la opción A
  (Figma S2-A / S2-A0): una tarjeta "Add photos", sin "From my products" ni Shape it.
- **Pruebas:** 123 pruebas de la app, 0 fallas; flujo real en el simulador; capturas iguales a Figma.

## Build 101

- **Fecha:** 19 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `34a6b83f` · Pedido por la PO ("si", 9:58).
- **Qué cambia:** arreglos del 19 nov (ver "Rama · arreglos del 19 nov"): Add cierra el menú y lo nuevo queda en el board;
  título en vivo en Words/Layout/Letters (Figma T1b); papelera tipo Instagram (Figma S4t-A/B); el menú de mantener
  presionado cabe; Choose a style sin "＋ My idea".
- **Pruebas:** 122 pruebas de la app, 0 fallas; flujo real probado en el simulador (ShopDesignUITests).

## Build 100

- **Fecha:** 18 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `fbbb837e` · Pedido por la PO ("ok", 22:02).
- **Qué cambia:**
  - Title & design (Figma T1–T3): Words · Layout (6 formas del título, tamaño, espacio, color) · Letters (19 letras,
    7 nuevas gratis) · Add (texto, etiqueta + flecha, cuadro, botón, marco, línea, destello, cinta, forma).
  - Mantener presionado: Front · Back · Duplicate · Delete · Edit words. Los productos también van atrás.
  - Background › Cut (Figma T4): foto + color, franja, tarjeta adentro, marco doble, arco; productos fuera del borde.
  - My idea apagado (costaba) y sin el texto "About 2 cents".
- **Pruebas:** 122 pruebas de la app, 0 fallas (CI `44446150645`). Capturas del simulador comparadas con Figma.
- **Diseño:** docs/design-audit/build-100/cambios.md.

## Build 99

- **Fecha:** 18 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `0cb3b834` · Pedido por la PO ("ok", 18 nov).
- **Qué cambia:**
  - Choose a style en carrusel (Figma S3p-B 3078:319): Collage, Wear it, sus estilos guardados y ＋ My idea.
  - My idea (Figma S3i-C 3078:418 / S3i-D 3078:499): sube la captura de un board y la app copia fondo, textos y
    lugares con SUS productos (por tipo). Se guarda en el iPhone. Usa el servidor `80a64109` (en vivo 18 nov).
  - Prueba real: cada producto cae 98-100 % sobre su lugar; la IA no ve giros pequeños (4-6°).
- **Pruebas:** 111 pruebas de la app, 0 fallas (CI `44370166492`).
- **Diseño:** docs/design-audit/build-99/cambios.md.

## Build 98

- **Fecha:** 17 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `f92efc93` · Pedido por la PO ("yes", 17 nov).
- **Qué cambia:**
  - Your board: "Add another photo or item" (link azul, Figma S4+ 3073:300, opción 3 elegida por la PO). Los
    productos ya colocados no se mueven; Add products muestra "Back to my board".
  - La tarjeta Shop board de Home abre primero los boards guardados + "+ New Shop board" (Figma S0 3074:270).
  - Mismo límite de tamaño para todos los productos (PO: "algunos se pueden extender a mega grandes, otros se limitan").
  - Prueba del video de Wear it con 3 minutos en CI (fallaba sin ninguna prueba fallida).
- **Pruebas:** 106 pruebas de la app, 0 fallas (CI `44197581274`).
- **Diseño:** docs/design-audit/build-98/cambios.md.

## Build 97 (código del build 95)

- **Fecha:** 17 nov 2026 · **Rama:** `feature/shop-board` · **Commit:** `de036d94` · Pedido por la PO ("ok", 17 nov).
- **Qué cambia:**
  - Shop board: sin el botón "✦ Shape it" (PO 16 nov: cuesta dinero por foto; el código queda apagado).
  - Zoom inteligente en el editor: los zooms del motor llegan con su velocidad (entra y sale suave) y su punto (cara,
    producto, parte del cuerpo). Se pueden mover, borrar o cambiar como siempre, con los rombos.
- **Pruebas:** 103 pruebas de la app, 0 fallas (CI `43991666808`).
- **Diseño:** docs/design-audit/build-95/cambios.md.
- **Subida:** falló 3 veces en el paso de exportar a App Store Connect con "exportArchive Error Downloading App
  Information" (el archivo sí se creó; runs 95 ×2 y 96). La PO revisó App Store Connect y pidió "try again": el
  4.º intento subió como **build 97** (VALID, 16:16 ET). Los números 95 y 96 no existen en TestFlight.

## Build 94 — 2026-11-15
- **Resultado:** ✅ subido a TestFlight el 15 nov a las 14:41 ET (VALID) · commit del pedido `48003e28`
- **Rama (según el historial de git):** feature/shop-board  ·  **Commit de la app:** `94577d79`
- **Qué cambió (PO 14 nov, diseñado primero en Figma W1/W2/W4):**
  - **Wear it con video de fondo:** foto o video al crear el board; el video (máximo 12 s, con sonido) corre detrás de los productos, el título y la marca, todo junto desde el primer cuadro. Se comparte como MP4 9:16 (TikTok video, Instagram story, Fotos). Se guarda con el board.
  - 99 pruebas automáticas, 0 fallas (4 nuevas del video, una crea un video de 14 s y revisa que el resultado sea 12 s, 1080 × 1920).
  - Pendiente medir en el iPhone cuánto tarda en crear el video (en la computadora de pruebas tardó ~80 s sin chip de video).
- **Pantallas nuevas o cambiadas:** ver [design-audit/build-94](design-audit/build-94/cambios.md).

## Build 93 — 2026-11-14
- **Resultado:** ✅ subido a TestFlight el 14 nov a las 16:56 ET (VALID) · commit del pedido `b9f18d7e`
- **Rama (según el historial de git):** feature/shop-board  ·  **Commit de la app:** `d3e8aaa3`
- **Qué cambió (todo pedido por la PO el 14 nov, diseñado primero en Figma):**
  - **Shop board · plantilla Wear it:** su foto usando la ropa ocupa todo el board, los productos van a la izquierda y el título va en blanco abajo; la galería se abre sola después de Create board. Reemplaza "+ More soon".
  - **Shop board · × roja** para quitar el producto elegido en Your board; los demás se quedan en su lugar.
  - **Shop board · "YOUR BRAND" editable** (Title › Bottom line), guardado con el board.
  - **B-roll · bocina por toma** en "Ready to edit": apagada por defecto; encendida manda `broll_sound: "1"` y el servidor (ya en vivo desde las 15:58) la pone debajo de la voz al 30 %.
  - 95 pruebas automáticas, 0 fallas.
- **Pantallas nuevas o cambiadas:** ver [design-audit/build-93](design-audit/build-93/cambios.md).

## Build 92 — 2026-11-14
- **Resultado:** ✅ subido a TestFlight el 14 nov a las 16:00 ET (VALID) · commit del pedido `38803bc9`
- **Rama (según el historial de git):** feature/shop-board  ·  **Commit de la app:** `90532ee8`
- **Qué cambió:**
  - **Clon con cámara delantera (PO 14 nov: "debe ser ambas"):** botón para cambiar de cámara arriba a la derecha, solo antes del primer clon (todos los clones usan la misma cámara). Con la cámara delantera el teléfono se queda quieto (soporte), no se escanea el cuarto: el botón de grabar está listo de inmediato, el recorte de la persona lo hace Vision en cada cuadro, los clones de antes se ven en la vista previa (como selfie, en espejo) y el video final queda sin espejo, con cada clon donde estaba. Archivo nuevo `CloneFront.swift`.
  - **Cortes que fallaron:** ya no abren el editor ("Couldn't open this cut", no hay borrador); abren la pantalla "Processing issue" con Try again (el servidor rehace el corte con los videos que ya tiene).
  - 87 pruebas automáticas, 0 fallas (3 nuevas del Clon delantero).
- **Pantallas nuevas o cambiadas:** botón de cambiar cámara en la grabación del Clon (no está en Figma todavía; pendiente agregarlo). Diseño aparte (propuesta, sin programar): E4s "B-roll: sonido por toma" (Figma 3060:354).

## Build 91 — 2026-11-14
- **Resultado:** ✅ subido a TestFlight el 14 nov a las 14:45 ET (VALID) · commit del pedido `6e7c65c3`
- **Rama (según el historial de git):** feature/shop-board  ·  **Commit de la app:** `4a028623`
- **Qué cambió (reporte de la PO con video del build 90: 10 cuadritos dando vueltas para siempre):**
  - **Causa:** cada foto se procesaba (Vision, quitar fondo) al mismo tiempo en los pocos hilos de trabajo de la app; con 10 fotos se llenaban todos y nada más podía correr, ni siquiera los límites de tiempo. Pasaba igual en builds anteriores al elegir varias fotos.
  - **Arreglo:** el trabajo pesado de las fotos va en su propia fila, una foto a la vez, fuera de esos hilos; los límites de tiempo son relojes normales que siempre se cumplen (45 s para abrir, 25 s para quitar el fondo; si no, se usa la foto tal cual o se quita con aviso).
  - **Diagnóstico (`e6aad899`):** se anota cada paso de cada foto (elegida, tipo de archivo, abierta con tamaño y tiempo, procesada o fallida) para verlo en Profile → Report a Problem.
  - 84 pruebas automáticas, 0 fallas (nuevas: 12 fotos de 1024×1024 a la vez terminan todas; el límite de tiempo se cumple aunque el trabajo no termine).
- **Pantallas nuevas o cambiadas:** ninguna.
- **Pendiente o con problemas:** los del build 90.

## Build 90 — 2026-11-14
- **Resultado:** subido a TestFlight (listo, 11:14 ET)
- **Rama (según el historial de git):** feature/shop-board  ·  **Commit de la app:** `56d2fd68`  ·  **Commit del pedido a TestFlight:** `7d2859cc`
- **Qué cambió (pedidos de la PO, 14 nov):**
  - **Fotos PNG que se quedaban "uploading" (`49dbe478`):** el selector esperaba a que cargaran todas las fotos, sin límite de tiempo. Ahora se cierra al elegir, cada foto carga en su propio cuadro con un límite de 45 s (si no carga, se quita y sale "No se pudo abrir una foto. Prueba con otra."), las fotos grandes se leen a máximo 2400 px, y los PNG que ya vienen sin fondo se usan tal cual (sin pasar por el quitafondos).
  - **De 1 a 12 productos (`f95eb3db`, `26ff5c90`):** antes de 3 a 8. "Pick 1–12 items for your board." Con 1 o 2 productos van grandes en el centro; de 9 a 12, en filas de tres entre el título y "YOUR BRAND" (Shuffle los cambia de lugar). De 3 a 8 sigue el acomodo de Figma.
  - 82 pruebas automáticas, 0 fallas (nuevas: PNG transparente, archivo dañado, PNG enorme, de 9 a 12 y 1 producto).
- **Pantallas nuevas o cambiadas:** Add products (texto 1–12) y el acomodo del board con 1–2 y 9–12 productos. **Estos acomodos no están en Figma.**
- **Pendiente o con problemas:** Figma de Your board (build 89) y los acomodos nuevos; los mismos del build 85.

## Build 89 — 2026-11-14
- **Resultado:** subido a TestFlight (listo, 07:39 ET)
- **Rama (según el historial de git):** feature/shop-board  ·  **Commit de la app:** `861c91b7`  ·  **Commit del pedido a TestFlight:** `ecc13ff9`
- **Qué cambió (reporte de la PO con captura del build 88):**
  - **Board más grande** en "Your board": ocupa todo el espacio libre (antes 218 pt de ancho).
  - **Tarjetas Title / Shuffle / Background** en una línea, con "…" si no cabe; Background dice "✨ Match" cuando el fondo es automático.
  - **El título se mueve** como un producto (arrastrar, pellizcar, girar). Shuffle lo regresa. Se guarda con el board.
  - Capturas de prueba en el simulador (workflow nuevo `cutsell-ios-quick-shots.yml`, solo bajo pedido): la pestaña Shop boards sí muestra la barra de abajo con el código actual.
  - Pruebas automáticas: todas pasan (nueva: mover el título).
- **Pantallas nuevas o cambiadas:** Your board. Ver docs/design-audit/build-89/. **Figma todavía no se actualizó** (no se pudo conectar).
- **Pendiente o con problemas:**
  - La PO vio la pestaña Shop boards sin barra en su teléfono; en el simulador sí sale. Hay que confirmar qué build tenía instalado.
  - Los mismos del build 85.

## Build 88 — 2026-11-13
- **Resultado:** subido a TestFlight (listo, 13:41 ET)
- **Rama (según el historial de git):** feature/shop-board  ·  **Commit de la app:** `506020f1`  ·  **Commit del pedido a TestFlight:** `96f8646b`
- **Qué cambió (reportes de la PO en el build 87):**
  - **Mover, agrandar y girar (`f14b08cc`):** antes había que tocar el producto primero para poder pellizcarlo o girarlo, y el gesto de mover se peleaba con el de pellizcar. Ahora una sola capa lee todos los dedos a la vez: un dedo mueve el producto que está debajo; dos dedos lo agrandan y lo giran al mismo tiempo, sin tocarlo antes. Los productos chicos tienen un área de 44 pt para agarrarlos.
  - **"Match my products":** antes mezclaba todos los colores y casi sin color, así que salía beige con cualquier producto. Ahora manda el color principal de los productos: fondo claro con 32–60 % de color (rosa claro, azul claro, verde claro…). Si todos son neutros (blanco, negro, gris, crema), el fondo queda neutro claro.
  - 75 pruebas automáticas, 0 fallas (nuevas: producto bajo el dedo, fondos distintos para productos distintos).
- **Pantallas nuevas o cambiadas:** ninguna (mismo diseño; cambian los gestos y el color automático).
- **Pendiente o con problemas:** los mismos del build 85.

## Build 87 — 2026-11-13
- **Resultado:** subido a TestFlight (listo, 08:29 ET)
- **Rama (según el historial de git):** feature/shop-board  ·  **Commit de la app:** `3c9ed3b9`  ·  **Commit del pedido a TestFlight:** `c8cb4491`
- **Qué cambió:**
  - **Arreglo (reporte de la PO en el build 86):** la pestaña Shop boards no mostraba la barra de abajo, así que no había forma de volver a Create (Home) ni a otras pestañas. Cada pestaña dibuja su propia barra y a esta le faltaba. Ahora la muestra con Shop boards marcada.
  - 73 pruebas automáticas, 0 fallas (una nueva revisa que la pestaña tenga la barra).
- **Pantallas nuevas o cambiadas:** ninguna (la pestaña ahora se ve como en Figma `3055:516`).
- **Pendiente o con problemas:** los mismos del build 85.

## Build 86 — 2026-11-12
- **Resultado:** subido a TestFlight (listo, 23:50 ET)
- **Rama (según el historial de git):** feature/shop-board  ·  **Commit de la app:** `c1f74b58`  ·  **Commit del pedido a TestFlight:** `9646247a`
- **Qué cambió (decisión de la PO, 12 nov):**
  - Los Shop boards guardados salen de Edits y tienen su **propia pestaña** en la barra de abajo, entre Edits y Plan: "Shop" arriba y "boards" abajo, con un ícono nuevo de collage. Todos los íconos de la barra quedan en la misma línea.
  - Pestaña Shop boards: título "Shop boards", "Your boards, saved as you make them.", "+ New Shop board" y los boards guardados (tocar abre "Your board"; "••• → Delete").
  - **Edits** vuelve a estar como en el build 84 (sin el segmento "Shop boards").
  - Figma: componente "App · Barra de abajo" (3012:31) con 5 pestañas (cambia todas las pantallas) y la pantalla 3055:516.
  - 72 pruebas automáticas, 0 fallas (la primera corrida falló porque se cerró el simulador de GitHub; la segunda pasó completa).
- **Pantallas nuevas o cambiadas:** barra de abajo, pestaña Shop boards, Edits. Ver docs/design-audit/build-86/.
- **Pendiente o con problemas:** los mismos del build 85.

## Build 85 — 2026-11-12
- **Resultado:** subido a TestFlight (listo, 21:21 ET)
- **Rama (según el historial de git):** feature/shop-board  ·  **Commit de la app:** `f8ca1aa8`  ·  **Commit del pedido a TestFlight:** `2e5872b2`
- **Qué cambió (pedido de la PO, diseño hecho en Figma el 12 nov):**
  - **Your board · mover a mano (S4 / S4e):** arrastrar un producto lo mueve y lo pasa al frente con borde azul; con un producto elegido, pellizcar cambia el tamaño (0.3× a 3×) y girar con dos dedos lo voltea; tocar el board termina. Shuffle y otra plantilla borran lo movido. La imagen de 1080×1920 sale igual que en pantalla.
  - **Shop boards guardados (Edits › Shop boards, Figma 3e `3055:516`):** cada board se guarda solo en el iPhone mientras se arma (productos, lo movido, plantilla, letras, fondo, link, caption, miniatura). Segmento nuevo "Shop boards" en Edits con "+ New Shop board", los boards guardados (tocar abre "Your board" como quedó) y "••• → Delete" con confirmación.
  - 71 pruebas automáticas, 0 fallas (nuevas: mover / tamaño / girar, guardar y abrir un board).
- **Pantallas nuevas o cambiadas:** Your board, Edits › Shop boards. Ver docs/design-audit/build-85/.
- **Pendiente o con problemas:**
  - Los boards se guardan solo en el iPhone (no en la nube): si se borra la app, se pierden.
  - Falla del build 79 al detener una grabación con Auto-pause: todavía sin arreglar.
  - Shape it: el servidor sigue sin deploy.

## Build 84 — 2026-11-12
- **Resultado:** subido a TestFlight (listo, 19:41 ET)
- **Rama (según el historial de git):** feature/shop-board  ·  **Commit de la app:** `2ccb453d` (mismo que el 83)  ·  **Commit del pedido a TestFlight:** `350b31e8`
- **Qué cambió:** nada en la app. Es la misma versión del build 83 (links según dónde se publica); se vuelve a subir porque Apple no procesó el 83.
- **Pantallas nuevas o cambiadas:** las del build 83 (docs/design-audit/build-83/).
- **Pendiente o con problemas:** ver build 83.

## Build 83 — 2026-11-12
- **Resultado:** ❌ se subió (17:11 ET) pero Apple nunca lo mostró en TestFlight; 2 h después no existía en App Store Connect. Se volvió a subir igual como build 84.
- **Rama (según el historial de git):** feature/shop-board  ·  **Commit de la app:** `2ccb453d`  ·  **Commit del pedido a TestFlight:** `867c2718`
- **Qué cambió (diseño cambiado en Figma el 12 nov a pedido de la PO):**
  - **Add products:** se quitó "Paste a link". Quedan "From my products" y "From photos".
  - **Share:** el campo dice "Amazon / affiliate link" (opcional). "Post as TikTok photo" → "Tag your TikTok Shop product in TikTok"; "Instagram story" → "Your link goes on the link sticker"; "Save to Photos" ahora también copia link y caption; nota nueva abajo.
  - **Nuevo aviso de TikTok Shop (S5b):** al tocar "Post as TikTok photo" sale una hoja con 3 pasos (abrimos TikTok, "Add link" → "Products", elegirlo del Showcase) y "Open TikTok".
  - Por qué: en TikTok el link del caption no se puede tocar y los productos de TikTok Shop solo se ligan dentro de TikTok; el link de Amazon sirve para la bio, la historia y copiar.
  - Textos en español nuevos; 66 pruebas automáticas, 0 fallas.
- **Pantallas nuevas o cambiadas:** Add products, Share, aviso de TikTok Shop. Ver docs/design-audit/build-83/. Las pantallas viejas quedaron en Figma en "🗄 Reemplazadas".
- **Pendiente o con problemas:**
  - Falla del build 79 al detener una grabación con Auto-pause: todavía sin arreglar.
  - Shape it: el servidor sigue sin deploy.

## Build 82 — 2026-11-12
- **Resultado:** subido a TestFlight (listo, 15:12 ET)
- **Rama (según el historial de git):** feature/shop-board  ·  **Commit de la app:** `e8d4b60f`  ·  **Commit del pedido a TestFlight:** `e860f952`
- **Qué cambió:**
  - **Arreglo del Shop board (reporte de la PO en el build 81):** al elegir una foto (desde Fotos, después de pegar un link o después de elegir uno de tus productos) se cerraba todo el Shop board y se perdía lo agregado. Causa: el selector de fotos se cerraba dos veces y la segunda cerraba la pantalla de abajo. Ahora se cierra una sola vez; la foto de un producto se pide cuando la lista de productos ya terminó de cerrarse.
  - Nuevo workflow `cutsell-ios-crash-logs.yml` (solo bajo pedido) para leer los reportes de fallas de TestFlight (solo tipo de falla y la parte del código; sin correo ni comentarios).
  - 65 pruebas automáticas en el simulador, 0 fallas.
- **Pantallas nuevas o cambiadas:** ninguna (mismo diseño que el build 81).
- **Pendiente o con problemas:**
  - Reporte de falla de TestFlight del build 79: la app se cerró al detener una grabación con Auto-pause (`AutoPauseRecorder.stop`, `markAsFinished`). Todavía sin arreglar.
  - Shape it: el servidor sigue sin deploy. Prueba real con Nano Banana: 4 de 4 bien, US$0.14. OpenAI: el proyecto no tiene acceso a modelos de imagen.

## Build 81 — 2026-11-12
- **Resultado:** subido a TestFlight (13:32 ET)
- **Rama (según el historial de git):** feature/shop-board (sale de feature/broll-after-stop, build 80)  ·  **Commit de la app:** `03fc369f`  ·  **Commit del pedido a TestFlight:** `84f934c3`
- **Qué cambió:**
  - Nueva función **Shop board** (Figma, página "💡 10 · Shop board (propuesta)"): en Inicio, tarjeta "Shop board" con "NEW" debajo de los atajos.
  - **Add products:** 3–8 productos desde "From my products", "From photos" (el iPhone quita el fondo con Vision y muestra "✓ No background") o "Paste a link" (guarda el link como link de afiliado; no descarga fotos del link, pide la foto desde Fotos). Miniaturas con "×". "✦ Shape it" solo en ropa y zapatos.
  - **Shape it:** pantalla "Before · flat" / "After · shaped" con "Uses AI", "Use shaped", "Keep flat" y "Retry". Llama al servidor (`/v1/shop/shape`), que todavía no está publicado: por ahora muestra "Retry".
  - **Choose a style:** Everyday chic, Trendy inspo, Look for less y "+ More soon".
  - **Your board:** vista 9:16 con los productos recortados y sombra suave; "Title", "Shuffle", "Background" y "Next: share".
  - **Title & fonts:** "Big title", "Script line", 6 parejas de letras gratis incluidas en la app (Google Fonts, licencia OFL 1.1, cada una con su archivo de licencia) y "Title color" ("✨ Matches your products" por defecto). Nueva sección "Font credits" en Profile → Help.
  - **Background:** pestañas Colors / Textures / My photo; "✨ Match my products" encendido por defecto (saca los colores de los productos en el iPhone); colores de los productos + "Custom"; Classic (8 colores); 8 texturas dibujadas con código (sin imágenes ni licencias).
  - **Share:** "Affiliate link", caption con "#ad" automático (y la línea de Amazon Associates si es de Amazon), "Post as TikTok photo", "Instagram story", "Save to Photos" (1080×1920) y "Copy link & caption".
  - Sin logos ni letras de Amazon o Walmart.
  - 65 pruebas automáticas en el simulador (incluye quitar fondo con máscara sintética, links sin descargar fotos, Shape it solo en ropa/zapatos, Match, color a mano apaga Match, las 12 fuentes, "#ad", exportación 9:16).
- **Pantallas nuevas o cambiadas:** Inicio (tarjeta Shop board), Add products, Shape it, Choose a style, Your board, Title & fonts, Background (Colors / Textures / My photo), Share, Font credits. Ver docs/design-audit/build-81/.
- **Pendiente o con problemas:**
  - El servidor de "Shape it" está solo en la rama `feature/shop-board-server` (commit `5068f3f4`), apagado por defecto y **sin deploy**.
  - Decisiones provisionales (Figma no las define), aprobadas por la PO para probar en este build: mismo acomodo en las 3 plantillas; lugares para los productos 7 y 8; tamaño 9:16; "YOUR BRAND" sin campo para editar; estados sin diseño (Match apagado, color elegido, "Your pick", "+ Add photo"); círculos sin ícono; cuadro de link, mensajes de error, lista de productos, créditos de fuentes y pestaña "My photo" con estilo sencillo; "1 credit per item" sin sistema de créditos; Match tiñe las texturas; "Carousel" en TikTok aunque es una imagen; caption con "for fall 🍂".
  - Instagram Stories necesita un Facebook App ID que la app no tiene: por ahora guarda el board, copia el link y abre la cámara de historias.
  - Falta probar en un iPhone real (quitar fondo y la detección de ropa/zapatos solo funcionan en el teléfono).

## Build 80 — 2026-11-11
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/broll-after-stop  ·  **Commit de la app:** `262c9378`  ·  **Commit del pedido a TestFlight:** `224841a6`
- **Qué cambió:**
  - Con "+ B-roll" encendido, "Upload" en la cámara abre la galería en 2 pasos (Figma F1 3026:328 → F2 3026:366 → F3 3026:416):
    - "Your talking video" · "1 of 2": uno o varios videos, numerados en el orden en que se tocan; se unen en ese orden.
    - "B-roll shots" · "2 of 2": videos y fotos ("PHOTO" en lugar de la duración), numerados 1, 2, 3, todos con "✓ B-roll". Incluye "Record shots instead" (abre la cámara de B-roll) y "Add N shots".
  - La "✕" cierra la galería en el paso 1 y vuelve al paso 1 en el paso 2 (decisión de la PO, 11 nov).
  - "Ready to edit" (Figma E4 3023:439 y F4 3026:471): número azul en cada toma, mantener y arrastrar para cambiar el orden, "Hold and drag to change the order." y la fila "Keep this order" (encendida por defecto). Si el video hablando viene de la galería: "Talking · N clips · 1:20" y "Joined in your order".
  - Las fotos se suben como B-roll tipo "photo" (JPEG, máximo 1920 px). En el editor y en la exportación del iPhone hacen un zoom lento (de 1.0 a 1.08, en línea recta, igual que el servidor).
  - Cada clip se manda con sus marcas: clip_type (primary / broll), broll_kind (video / photo), broll_order (1..N) y broll_keep_order (1 / 0).
  - Arreglo: antes de subir, al hacer más liviano un video se perdían sus marcas (B-roll / voz) y el nombre del álbum. Ahora se conservan, también al retomar una subida.
  - Los clips de B-roll no sacan voz propia al subir (van encima de la voz).
  - Pruebas automáticas nuevas (galería en 2 pasos, varios videos hablando en orden, fotos y videos con su orden, arrastrar cambia el orden, zoom de fotos, marcas que no se pierden, sin B-roll = igual que hoy).
- **Pantallas nuevas o cambiadas:** Galería de 2 pasos (nueva: "Your talking video" y "B-roll shots"), Ready to edit (números, arrastrar, "Keep this order", versión desde galería), editor (zoom en fotos de B-roll). Ver docs/design-audit/build-80/.
- **Pendiente o con problemas:**
  - El motor (Haiku para las imágenes, orden 1-2-3, fotos con zoom, varios videos hablando) está solo en la rama feature/broll-after-stop-engine (commit `b6c8aa1e`), **sin deploy**. Hay que publicar juntos el worker de Modal y el servidor de Render: si se publica solo uno, las fotos fallan.
  - Hasta ese deploy, el servidor de hoy no acepta fotos como fuente: un proyecto con fotos de B-roll puede fallar al subir.
  - Mientras se copian los videos y fotos de la galería, el botón azul muestra el aro de carga (no está en Figma).
  - Falta probar en un iPhone real.

## Build 79 — 2026-11-10
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/broll-after-stop (sale de feature/clon-ar-autopausa, build 78)  ·  **Commit de la app:** `5ad00288`  ·  **Commit del pedido a TestFlight:** `679152ab`
- **Qué cambió:**
  - En la cámara de Grabar se quitaron los chips Talk / B-roll. En su lugar hay un solo interruptor: "+ B-roll" (apagado, por defecto) / "✓ B-roll after" (encendido, azul 3D) con el aviso "After STOP you'll add product shots" (Figma E1 3023:324 y E1b 3024:331).
  - La parte hablada se graba siempre con Auto-pause, como antes.
  - Con el interruptor apagado, después de STOP sale "Choose your style" como hoy.
  - Con el interruptor encendido, después de STOP se abre la **cámara de B-roll** (Figma E3 3023:387): etiqueta verde "B-roll", solo Flip / Flash / Grid / Mirror, "Auto-pause off · records everything", cada toque graba una toma corta con la pastilla roja "● Shot N · 0:03", miniaturas con "×" y un "+" punteado, "Upload" para agregar clips de la galería y botón azul "Done".
  - Nueva pantalla **"Ready to edit"** (Figma E4 3023:439): tarjeta "Your video" ("Talking · 0:24", "Silences removed") y tarjeta "B-roll · N shots" con "×", "+" y "We'll place them over your voice at the right moments."; "Continue" lleva a "Choose your style" (sin cambios).
  - La parte hablada sale marcada como voz (clip_type "primary") y cada toma como B-roll (clip_type "broll", la misma marca del interruptor B-roll de la galería). Todo sube junto en un solo proyecto.
  - 28 pruebas automáticas en el simulador (nuevas: interruptor apagado = flujo de hoy, encendido = cámara de B-roll, tomas marcadas "broll", clip de galería marcado, textos, "Ready to edit" cabe en un iPhone SE).
- **Pantallas nuevas o cambiadas:** Cámara de Grabar (interruptor B-roll), Cámara de B-roll (nueva), Ready to edit (nueva). Ver docs/design-audit/build-79/.
- **Pendiente o con problemas:**
  - El motor que pone el B-roll encima de la voz está solo en la rama feature/broll-after-stop-engine (commit `623cfd8f`), **sin deploy**. Hasta que se publique, el servidor de hoy une los clips B-roll al final del video y les corta silencios como a cualquier clip.
  - Falta probar la cámara de B-roll en un iPhone real.
  - "‹" en la cámara de B-roll vuelve a la cámara de Grabar y descarta lo grabado (Figma no lo define; queda por confirmar).

## Build 78 — 2026-11-09
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/clon-ar-autopausa  ·  **Commit de la app:** `71ae403e`  ·  **Commit del pedido a TestFlight:** `42720ba5`
- **Qué cambió:**
  - En Grabar, la usuaria elige el modo con chips: **Talk** o **B-roll** (se quitó la detección de cara / persona).
  - Talk = auto-pausa por voz (los silencios de más de 0,7 s no se guardan).
  - B-roll = se guarda todo lo grabado, sin auto-pausa ni parada automática, y el clip queda marcado como B-roll (en el archivo y como tipo de clip "broll").
  - En la galería, cada clip tiene su interruptor "B-roll".
  - La cámara nunca es más alta que la pantalla: la hoja "Choose your style" vuelve a subir completa; el aviso de B-roll flota.
  - El interruptor de Auto-pausa vuelve al azul #1769FF.
  - Pruebas automáticas nuevas: modos a/b/c y que la cámara quepa en un iPhone Pro Max y en un SE.
- **Pantallas nuevas o cambiadas:** Cámara (Grabar), Choose your style, Galería, Mix, pantalla de subida.
- **Pendiente o con problemas:**
  - El motor del servidor todavía no usa la marca de B-roll: sigue cortando silencios en los clips B-roll y no los pone encima de la voz (el motor no se cambió).
  - Falta revisar Clon, auto-pausa y B-roll en un iPhone real.
  - La auditoría de diseño completa de este build está en docs/design-audit/build-78/.

## Build 77 — 2026-11-08
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/clon-ar-autopausa  ·  **Commit de la app:** `e5895e3a`  ·  **Commit del pedido a TestFlight:** `e58560bd`
- **Qué cambió:**
  - Se quitó el "Split clone" de 2 tomas.
  - Nuevo **Clon AR** (beta): hasta 4 clones, usa ARKit y el video se arma en el mismo iPhone.
  - Auto-pausa por voz en Grabar.
  - Botón de B-roll con detección de cara / persona; los tramos de B-roll quedan marcados en el video.
  - Suscripción cancelada: aviso con fecha "todo se va a borrar y no se puede recuperar" en Create y en You (solo aparece si el servidor dice que la suscripción está cancelada).
  - Si la cuenta se va (borrada, suscripción terminada o sesión cerrada) se borran del iPhone todos los recordatorios del Week Plan.
  - Política de privacidad: cuando termina una suscripción cancelada, se borra todo.
  - 22 pruebas automáticas en el simulador, con datos de prueba.
- **Pantallas nuevas o cambiadas:** Cámara (Grabar: Clon AR, Auto-pausa, B-roll), inicio de Create (aviso), You (aviso), Política de privacidad.
- **Pendiente o con problemas:**
  - En el iPhone, la hoja "Choose your style" no subía completa (el botón Create quedaba escondido) porque la columna derecha de la cámara quedó muy alta. Se arregló en el build 78.
  - Los interruptores de Auto-pausa / B-roll salían turquesa en vez del azul #1769FF. Se arregló en el build 78.
  - Falta revisar en un iPhone real los tiempos del Clon y de la auto-pausa.

## Build 76 — 2026-11-07
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** build/apple-signup  ·  **Commit de la app:** `a2bb7fd0`  ·  **Commit del pedido a TestFlight:** `fb61e60e`
- **Qué cambió:**
  - Sign in with Apple para todos: no se crean cuentas de invitado nuevas.
  - Los teléfonos que seguían con cuenta de invitado inician sesión con Apple una vez después de actualizar, y sus videos pasan a esa cuenta.
  - Proceso de build: las herramientas de revisión de TestFlight corren aparte (por eso falló el 75); la llave de App Store solo se usa en los dos pasos que la necesitan.
  - Según la sesión de la Product Owner, este build también trae el aviso de borrado de cuenta con fecha, la cancelación de recordatorios al cerrar sesión y el texto de privacidad sobre el fin de la suscripción. Según el historial de git, esos tres cambios se guardaron el 8 de noviembre y entraron en el build 77.
- **Pantallas nuevas o cambiadas:** Bienvenida / inicio de sesión con Apple.
- **Pendiente o con problemas:** sin datos

## Build 75 — 2026-11-07
- **Resultado:** falló (no llegó a TestFlight)
- **Rama (según el historial de git):** build/apple-signup  ·  **Commit de la app:** `f55d379c`  ·  **Commit del pedido a TestFlight:** `7c55ee3d`
- **Qué cambió:**
  - Falló la subida, no llegó a TestFlight.
  - Se intentaba subir: los teléfonos con cuenta de invitado deben iniciar sesión con Apple una vez y sus videos pasan a la cuenta.
  - También cambios de seguridad y de pruebas del proceso de build.
- **Pantallas nuevas o cambiadas:** ninguna (no llegó a TestFlight).
- **Pendiente o con problemas:** la subida falló; 3 minutos después salió el build 76 con el mismo código y un arreglo de las herramientas del proceso de build.

## Build 74 — 2026-11-06
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** build/apple-signup  ·  **Commit de la app:** `ec168b3c`  ·  **Commit del pedido a TestFlight:** `f609bce6`
- **Qué cambió:**
  - La primera vez que se abre, la app pide Sign in with Apple (no más cuentas de invitado nuevas).
  - Pantalla de bienvenida con la marca.
  - Las sesiones de invitado ya guardadas siguen funcionando.
  - Sign in with Apple funcionando (comprobado en el iPhone de la Product Owner).
- **Pantallas nuevas o cambiadas:** Bienvenida / inicio de sesión con Apple.
- **Pendiente o con problemas:** los teléfonos que seguían como invitados todavía no tenían que iniciar sesión; eso llegó en el build 76.

## Build 73 — 2026-11-06
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** build/privacy-create  ·  **Commit de la app:** `04c49670`  ·  **Commit del pedido a TestFlight:** `c9c76e62`
- **Qué cambió:**
  - Estilo 3D "suave" para las burbujas de Create y los botones Grabar / Subir.
  - Texto de privacidad de la IA corregido para que diga la verdad (solo palabras, sin imagen; el producto solo se sugiere si no se eligió).
  - Al borrar la cuenta, la app manda el código de Apple para que también se cancele el inicio de sesión con Apple; mensaje amable para reintentar si el borrado no terminó.
- **Pantallas nuevas o cambiadas:** inicio de Create, Aviso de IA, You (borrar cuenta), Política de privacidad.
- **Pendiente o con problemas:** sin datos

## Build 72 — 2026-11-04
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** build/clon-and-style  ·  **Commit de la app:** `96b960a1`  ·  **Commit del pedido a TestFlight:** `bc3fd890`
- **Qué cambió:**
  - Estilo 3D suave (relieve bajo) en toda la app, donde quedaba el diseño viejo plano (pedido de la Product Owner: "busca todas las pantallas con el diseño viejo").
  - Plan: el botón del Week Plan, los días y las tarjetas con relieve más bajo (estaba muy alto).
  - This week y la hoja del video con tarjetas suaves en vez de bordes grises.
  - Botones compartidos, tarjetas del Perfil, barra del editor y hoja de Fonts en el mismo estilo.
  - También: Export, Clon, alertas, guía, Procesando, selector de producto, Products y TikTok.
- **Pantallas nuevas o cambiadas:** Plan, This week, Week Plan, Export, Clon, alertas, guía de uso, Procesando, Products, selector de producto, Editor, Perfil, Post to TikTok.
- **Pendiente o con problemas:** las burbujas grandes del inicio de Create quedaron con su 3D fuerte "por ahora"; pasaron al estilo suave en el build 73.

## Build 71 — 2026-11-04
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** build/clon-and-style  ·  **Commit de la app:** `980368ae`  ·  **Commit del pedido a TestFlight:** `c55f5dab`
- **Qué cambió:**
  - "Plan my week" se llama **Week Plan** en todos lados (en español: "Plan de la semana").
  - Desde Edits, Week Plan muestra solo los videos elegidos en una tira (1, 2, 3...), no todos otra vez.
  - Botones en 3D suave en Week Plan y en Edits › Add to Plan.
- **Pantallas nuevas o cambiadas:** Plan, Week Plan, inicio de Create, guía de uso, Export, Edits.
- **Pendiente o con problemas:** sin datos

## Build 70 — 2026-11-04
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** build/clon-and-style  ·  **Commit de la app:** `f8fd8824`  ·  **Commit del pedido a TestFlight:** `d5e5111b`
- **Qué cambió:**
  - Armar el plan en un solo pedido al servidor (antes era uno por video, ~11 s cada uno, y se cortaba al bloquear el iPhone); sigue guardando aunque se bloquee el iPhone.
  - Plan rediseñado: sin "In progress", Week Plan primero como un botón 3D grande, días y videos como tarjetas 3D flotantes, un solo enlace "See the whole week".
  - Texto sobre el video: ahora sí se mueve y cambia de tamaño con los dedos (queda encima de fotos y subtítulos).
- **Pantallas nuevas o cambiadas:** Plan, Week Plan, This week, Editor (texto sobre el video).
- **Pendiente o con problemas:** sin datos

## Build 69 — 2026-10-30
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** build/clon-and-style  ·  **Commit de la app:** `f68f6c28`
- **Qué cambió:**
  - Cambios pedidos tras probar el build 68:
  - Al tocar "Listo" en el teclado, el texto nuevo aparece en el video al momento (seleccionado, se puede mover y cambiar de estilo).
  - Hoja Fonts / Style: arrastrar hacia arriba la agranda, hacia abajo la achica o la cierra; mientras se escribe solo se ve el campo de texto sobre el teclado.
- **Pantallas nuevas o cambiadas:** Editor (Texto, hoja Fonts / Style).
- **Pendiente o con problemas:** el 31 de octubre la Product Owner reportó que el texto no se movía ni cambiaba de tamaño con los dedos; se arregló en el build 70.

## Build 68 — 2026-10-30
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** build/clon-and-style  ·  **Commit de la app:** `32e1f587`
- **Qué cambió:**
  - Barra del editor nueva: Edit · Audio · Text · Captions · Overlay · Style.
  - Edit abre Split, Delete, Duplicate (nuevo), Mirror, Rotate; Audio abre Voice over, Music, Volume, Speed.
  - Herramienta Texto nueva: tocar para elegir, tocar otra vez para cambiar el estilo, arrastrar y pellizcar.
  - Hoja Fonts / Style para subtítulos y textos: 33 letras, 10 estilos "Aa", colores de texto, resaltado, borde, fondo, sombra y espaciado (24 letras nuevas, las mismas que usa el servidor).
  - Hoja "What are you promoting?": una fila por marca (A-Z) que abre sus productos; agregar producto o marca en un paso; Products en orden A-Z.
- **Pantallas nuevas o cambiadas:** Editor (barra, Texto, Fonts / Style), hoja "What are you promoting?", Products.
- **Pendiente o con problemas:** la Product Owner pidió cambios del teclado y de la hoja de estilos al probarlo; llegaron en el build 69.

## Build 67 — 2026-10-30
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** build/clon-and-style  ·  **Commit de la app:** `1b839550`
- **Qué cambió:**
  - Editor: aviso "Almost no voice in this video. Check the cut." cuando el servidor cortó un video con muy poca voz (se muestra una vez, 6 s, al abrir).
- **Pantallas nuevas o cambiadas:** Editor (aviso).
- **Pendiente o con problemas:** el aviso depende de un cambio del servidor (rama fix/short-speech-cut); el historial no dice si ya está publicado.

## Build 66 — 2026-10-29
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** build/clon-and-style  ·  **Commit de la app:** `0e8a9663`
- **Qué cambió:**
  - Un video de la galería ya no falla con "no speech": si la voz sacada en el iPhone sale muda, se prueba con el original y si no, se sube el video entero.
  - Un video sin voz lo dice claro: "We couldn't hear anyone talking" (en español también), en vez de un "Error".
  - Clon: el video unido ya no sale más claro que el original (colores corregidos).
- **Pantallas nuevas o cambiadas:** Procesando (mensaje de error), Clon.
- **Pendiente o con problemas:** sin datos

## Build 65 — 2026-10-29
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** build/clon-and-style  ·  **Commit de la app:** `6b1ff40b`  ·  **Commit del pedido a TestFlight:** `3d8cac1c`
- **Qué cambió:**
  - Solo cambios de pruebas automáticas (la prueba del Clon compara los colores de otra forma).
- **Pantallas nuevas o cambiadas:** ninguna
- **Pendiente o con problemas:** sin datos

## Build 64 — 2026-10-29
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** build/clon-and-style  ·  **Commit de la app:** `3df55022`  ·  **Commit del pedido a TestFlight:** `6b1ff40b`
- **Qué cambió:**
  - "Split" pasa a ser **Clon (beta)** con el método de silueta: en la cámara aparece "Clon" con la etiqueta BETA.
  - Pantalla de inicio, "Creating your clone...", resultado con "Retake" / "Use this video", en español.
  - Se usa todo el segundo tramo y solo la persona del primero, con borde suave y colores igualados.
  - Si el recorte falla o el teléfono se movió mucho, se usan dos mitades con un centro suave y un aviso.
  - Según el documento del Clon, este build incluye también el estilo 3D y el ícono grande.
- **Pantallas nuevas o cambiadas:** Cámara, Clon.
- **Pendiente o con problemas:**
  - El video unido salía más claro; se corrigió en el build 66.
  - Límites conocidos (documento del Clon): la alineación solo corrige desplazamiento (no giro ni zoom); con audífonos Bluetooth graba el micrófono del teléfono.

## Build 63 — 2026-10-29
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/home-bubbly  ·  **Commit de la app:** `96140e74`
- **Qué cambió:**
  - Ícono de la app: el mismo, con la bolsa mucho más grande (unos 3/4 del ícono en vez de la mitad), fondo negro igual.
- **Pantallas nuevas o cambiadas:** ícono de la app.
- **Pendiente o con problemas:** sin datos

## Build 62 — 2026-10-29
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/home-bubbly  ·  **Commit de la app:** `8283de25`
- **Qué cambió:**
  - Todas las pantallas en el mismo estilo 3D "bubbly" de Create: fondo azul suave, botones, chips, selector y tarjetas en 3D.
  - Editor en 3D: botones de atrás, calidad y Export, y cada herramienta en una burbujita 3D (la abierta en azul).
  - Fondo del editor con los mismos brillos rosa / lila / azul de Create.
  - Perfil: tarjeta "This month" y secciones en 3D.
- **Pantallas nuevas o cambiadas:** Editor, Perfil y sus páginas, Plan, Week Plan, Export, Procesando.
- **Pendiente o con problemas:**
  - Dos pruebas automáticas fallan por razones de la prueba, no del estilo (según el documento del estilo 3D).
  - El 4 de noviembre la Product Owner dijo que el relieve estaba muy alto; se bajó en los builds 71 y 72.

## Build 61 — 2026-10-29
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/home-bubbly  ·  **Commit de la app:** `0fa60d58`
- **Qué cambió:**
  - Nuevo inicio de Create en 3D "bubbly": el logo de CutSell como protagonista (negro mate, rebota, letras que saltan; quieto si está activado "Reducir movimiento").
  - Botones Grabar y Subir en forma de píldora, burbujas redondas, hoja de recientes y barra de pestañas tipo cápsula.
  - Tarjeta "Stats" (Your results): reloj 3D azul que gira mientras cuenta el tiempo ahorrado y burbuja rosa con los videos editados (solo números reales).
  - Velocidad: un video 4K o pesado empieza su corte desde la voz y se aligera después; "listo" se ve antes; el corte terminado queda en el teléfono y el editor abre al momento.
- **Pantallas nuevas o cambiadas:** inicio de Create, barra de pestañas.
- **Pendiente o con problemas:** sin datos

## Build 60 — 2026-10-28
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** build/split-and-speed  ·  **Commit de la app:** `670442d0`  ·  **Commit del pedido a TestFlight:** `bc145e83`
- **Qué cambió:**
  - Ningún cambio nuevo: se volvió a subir el mismo código del build 59.
- **Pantallas nuevas o cambiadas:** ninguna
- **Pendiente o con problemas:** sin datos

## Build 59 — 2026-10-27
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** build/split-and-speed  ·  **Commit de la app:** `670442d0`
- **Qué cambió:**
  - Nuevo **Split clone** en Grabar (Record › Split): se graban dos partes y la app las une (versión básica y Pro).
  - Guía debajo del título, etiqueta de cada lado, en español.
  - Prueba automática con video de prueba para revisar la alineación.
- **Pantallas nuevas o cambiadas:** Cámara (entrada Split), pantallas del Split clone.
- **Pendiente o con problemas:**
  - La cámara misma (grabar, bloqueo, audífonos) necesita revisarse en un iPhone real.
  - Límites conocidos: la alineación solo corrige desplazamiento; con audífonos Bluetooth graba el micrófono del teléfono; Pro es lento en el simulador.
  - Reemplazado por el Clon con silueta en el build 64.

## Build 58 — 2026-10-27
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `d26267d9`
- **Qué cambió:**
  - Silenciar / volumen por parte ya funciona de verdad: antes una parte silenciada subía poco a poco hasta volumen completo. Arreglado en la vista previa y en la exportación del iPhone.
  - El resto son pruebas automáticas.
- **Pantallas nuevas o cambiadas:** Editor (Volumen).
- **Pendiente o con problemas:** sin datos

## Build 57 — 2026-10-27
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `fa43632e`
- **Qué cambió:**
  - Los botones del editor ya no se cortan ("Unmute" salía como "Unmu…").
  - Volumen dice qué parte cambia ("Selected part · 0:04–0:09") y cómo elegir una; la parte elegida tiene un borde azul más grueso.
- **Pantallas nuevas o cambiadas:** Editor (Volumen).
- **Pendiente o con problemas:** una parte silenciada subía hasta volumen completo; se arregló en el build 58.

## Build 56 — 2026-10-26
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `1475a61f`
- **Qué cambió:**
  - "Your results" más vivo: selector Semana / Mes / Total, números que van contando, un anillo de 24 horas que se llena con el tiempo ahorrado, barras de las últimas 8 semanas y la próxima meta.
- **Pantallas nuevas o cambiadas:** Perfil › Your results.
- **Pendiente o con problemas:** sin datos

## Build 55 — 2026-10-26
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `5850059a`
- **Qué cambió:**
  - "Your results" por Total, Este mes y Esta semana: horas ahorradas, jornadas de 8 horas, videos editados y tiempo de video.
  - Menos de una hora se muestra en minutos.
- **Pantallas nuevas o cambiadas:** Perfil › Your results.
- **Pendiente o con problemas:** sin datos

## Build 54 — 2026-10-26
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `d7a1e05b`
- **Qué cambió:**
  - Nueva sección Perfil › Your results: videos editados, tiempo total de video, horas ahorradas (20 min por video) y lo de este mes.
- **Pantallas nuevas o cambiadas:** Perfil › Your results (nueva).
- **Pendiente o con problemas:** sin datos

## Build 53 — 2026-10-26
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `e75e9a7b`
- **Qué cambió:**
  - Una sola puerta al Plan: Edits › Select, Products › Select y Export › Add to Plan abren Plan my week con los videos elegidos.
  - Plan my week permite elegir la red social ("Post on").
- **Pantallas nuevas o cambiadas:** Edits, Products, Export, Plan my week.
- **Pendiente o con problemas:** sin datos

## Build 52 — 2026-10-26
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `19a27279`
- **Qué cambió:**
  - Nueva sección Edits › Posted (por mes); se puede deshacer a mano ("Not posted", vuelve a Ready).
  - Los videos publicados o ya programados no se ofrecen en Plan my week.
  - Today: "Share to TikTok" pide confirmar; al decir que sí, lo marca como publicado, para el recordatorio y abre TikTok.
  - Plan y Edits cargan lo nuevo sin tener que deslizar para refrescar.
- **Pantallas nuevas o cambiadas:** Edits › Posted, Plan · Today, Plan my week.
- **Pendiente o con problemas:** sin datos

## Build 51 — 2026-10-26
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `96f72a49`
- **Qué cambió:**
  - Plan "opción B": la fila de días muestra los próximos 7 días desde hoy.
  - "Coming up" empieza después del día que se ve en la tarjeta (nada repetido).
- **Pantallas nuevas o cambiadas:** Plan.
- **Pendiente o con problemas:** la opción B quedó "para revisar" por la Product Owner.

## Build 50 — 2026-10-25
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `82387ee8`
- **Qué cambió:**
  - Inicio del Plan: tocar un día para verlo; los videos del día con foto, marca, producto y hora; tira "Coming up" con fotos grandes.
  - Si hoy no hay nada, se muestra primero el próximo día con videos.
  - Products: "Rename" pone marca y producto.
  - Edits y producto: elegir varios videos › Add to Plan (uno: hoja de horario; varios: Plan my week en ese orden).
- **Pantallas nuevas o cambiadas:** Plan, Products, Edits.
- **Pendiente o con problemas:** sin datos

## Build 49 — 2026-10-24
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `97ffa9d3`
- **Qué cambió:**
  - Plan my week · Between: filas "From" / "To" que caben en la pantalla.
- **Pantallas nuevas o cambiadas:** Plan my week.
- **Pendiente o con problemas:** sin datos

## Build 48 — 2026-10-24
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `3dc96de1`
- **Qué cambió:**
  - This week: dos videos por fila, como el Figma.
  - El selector "Between" cabe.
- **Pantallas nuevas o cambiadas:** This week, Plan my week.
- **Pendiente o con problemas:** las filas de "Between" se terminaron de acomodar en el build 49.

## Build 47 — 2026-10-24
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `2c84b832`
- **Qué cambió:**
  - Plan my week en una sola pantalla: tocar los videos en orden, Por día / Entre / Días / Empieza, mezclar productos.
  - This week: cada video abre una hoja para cambiarlo, moverlo de día u hora, o quitarlo.
  - Settings = recordatorios.
  - Export pregunta "WHERE TO?": guardar en Fotos o agregar al Plan (con hoja de horario).
  - Aviso "Time to post on {red social}". Nada se publica solo.
- **Pantallas nuevas o cambiadas:** Plan my week, This week, Export, hoja de horario.
- **Pendiente o con problemas:** el selector "Between" no cabía bien; se arregló en los builds 48 y 49.

## Build 46 — 2026-10-24
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `415f1987`
- **Qué cambió:**
  - Plan · Today: un solo botón azul "Share to TikTok", más "Save to Photos" y "Mark as posted".
  - El aviso de This week en colores claros.
- **Pantallas nuevas o cambiadas:** Plan · Today, This week.
- **Pendiente o con problemas:** sin datos

## Build 45 — 2026-10-24
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `6f79bd27`
- **Qué cambió:**
  - Un mismo anillo de colores para todas las esperas (carga del editor, envío de Sales Mix, exportar).
  - Pantallas nuevas en White Indigo: En cola, Export falló, Needs attention (Plan / Bulk), fila neutra para videos sin voz.
  - "Retry processing" en azul; saludo "Hi {nombre}".
- **Pantallas nuevas o cambiadas:** Procesando, Needs attention, Export, inicio de Create, Editor (carga), Products.
- **Pendiente o con problemas:** sin datos

## Build 44 — 2026-10-23
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `6a1ec805`
- **Qué cambió:**
  - Editor en White Indigo: paneles blancos, línea de tiempo gris, íconos negros, hoja de voice over.
  - Tarjeta de permiso del micrófono, íconos de overlay, botón de atrás chico, azul sólido.
  - "Retry processing" en la pantalla de error, también en español.
- **Pantallas nuevas o cambiadas:** Editor, Procesando (error).
- **Pendiente o con problemas:** sin datos

## Build 43 — 2026-10-23
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `939d8204`
- **Qué cambió:**
  - Botón de atrás White Indigo en las páginas del Perfil y en el editor; títulos en negrita.
  - Cámara sin logo; controles y anillo de grabar en el color de acento.
  - "Choose your style" (y todas las hojas de abajo) siempre en White Indigo, también sobre la cámara oscura.
  - Letra Plus Jakarta Sans en Perfil y listas; marco de vista previa en Export.
- **Pantallas nuevas o cambiadas:** Cámara, Choose your style, Perfil, Editor, Export, intro.
- **Pendiente o con problemas:** sin datos

## Build 42 — 2026-10-23
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `d21b4f2d`
- **Qué cambió:**
  - Hoja nueva "What are you promoting?" antes de Single / Bulk / Combine / Record / Faceless / Sales Mix: el producto viaja con los videos.
  - Edits Ready, detalle de producto y asignar en White Indigo.
  - Las pantallas del Plan y de productos mantienen la barra de abajo; botones azules de TikTok.
- **Pantallas nuevas o cambiadas:** hoja "What are you promoting?", inicio de Create, Edits, Products, Plan.
- **Pendiente o con problemas:** sin datos

## Build 41 — 2026-10-23
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `a29a6e0c`
- **Qué cambió:**
  - Nuevo Create White Indigo: solo logo, saludo, cuadrícula 2x2 (Record, Faceless, Sales Mix, Plan my week), zona punteada para subir con Single / Bulk / Combine, Recientes; barra de pestañas más delgada.
  - Se sube la versión que se ve en Fotos: un video editado (con canción, recorte o filtro) ya no se sube como el original mudo.
  - Si el servidor está ocupado, ya no es un error: el video espera "En cola" y se reenvía solo cada minuto.
  - Avisos push de Apple registrados con el servidor.
- **Pantallas nuevas o cambiadas:** inicio de Create, barra de pestañas.
- **Pendiente o con problemas:** sin datos

## Build 40 — 2026-10-23
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/white-indigo  ·  **Commit de la app:** `707ac939`
- **Qué cambió:**
  - Primer build con el diseño **White Indigo**: blanco en todos lados, letra Plus Jakarta Sans, logo nuevo, botones tipo píldora, hojas claras.
  - "Mix" pasa a llamarse "Sales Mix".
  - Barra de pestañas, Create, Edits, Procesando, Plan, Perfil, Ready, errores, permisos, anillo de exportar, intro y guía en blanco.
  - Voice over y teleprompter mantienen su diseño.
- **Pantallas nuevas o cambiadas:** casi todas: barra de pestañas, Create, Edits, Procesando, Ready, Plan, Perfil, permisos, errores, intro y guía.
- **Pendiente o con problemas:**
  - Faltaban las pantallas de error En cola, Export falló y Needs attention (llegaron en el build 45).
  - Las pantallas de "video muy largo / archivo muy grande" esperan una decisión de la Product Owner.
  - Esta rama no incluye arreglos posteriores de feat/ios-build24 que esperaban aprobación (según el documento White Indigo).

## Build 39 — 2026-10-23
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build24  ·  **Commit de la app:** `61f37247`
- **Qué cambió:**
  - Bulk / Mix sin tiempos: desde el inicio dice "We'll notify you when your videos are ready. You can keep using CutSell."
  - Filas de Bulk: En cola / Procesando / Listo, con barra de grupo "3 of 10 ready".
  - UN solo aviso por Bulk ("Your 10 videos are ready ✨" o "9 ready, 1 needs attention").
- **Pantallas nuevas o cambiadas:** Procesando (Bulk / Mix), Edits.
- **Pendiente o con problemas:** sin datos

## Build 38 — 2026-10-23
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build24  ·  **Commit de la app:** `39a80d21`
- **Qué cambió:**
  - Procesando: un video que lleva más de 8 minutos dice "Taking a little longer, we'll notify you" (Bulk / Mix).
- **Pantallas nuevas o cambiadas:** Procesando.
- **Pendiente o con problemas:** sin datos

## Build 37 — 2026-10-22
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build24  ·  **Commit de la app:** `568af596`
- **Qué cambió:**
  - Exportar en el iPhone desde el original de Fotos: 4K por defecto si el original es 4K (nunca se agranda), mismos cortes y elementos que la vista previa; el servidor queda de respaldo.
  - Nueva página Perfil › Preferences › Storage.
  - Plan my week: la exportación de noche y "Post to TikTok" también hacen el video en el iPhone.
  - "Restoring video…": si el servidor borró su copia por falta de uso, se rehace desde el original en Fotos (el plazo quedó en 3 días por pedido de la Product Owner).
  - Video donde nadie habla: "We couldn't hear anyone talking in this video" con "Use in Mix" (no "Retry").
  - Copia liviana con calidad exacta (10 Mb/s, menos de 950 MB).
- **Pantallas nuevas o cambiadas:** Export, Preferences › Storage, Procesando, Plan, Mix.
- **Pendiente o con problemas:** sin datos

## Build 36 — 2026-10-22
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build24  ·  **Commit de la app:** `97acf237`
- **Qué cambió:**
  - Un video pesado (por ejemplo, iPhone 1080p a 60) se aligera antes de subir, también los de iCloud.
  - Máximo 4 pedidos a la vez al servidor para las partes (80 a la vez fallaban en videos de 5 minutos).
  - El botón "Retry / Reintentar" crece en vez de cortar la palabra.
- **Pantallas nuevas o cambiadas:** Procesando (botón Retry).
- **Pendiente o con problemas:** sin datos

## Build 35 — 2026-10-22
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build24  ·  **Commit de la app:** `9c162aa2`
- **Qué cambió:**
  - Solo modo oscuro por ahora: el modo día se apagó y se escondió la opción "Appearance".
- **Pantallas nuevas o cambiadas:** Perfil (sin "Appearance"), Plan.
- **Pendiente o con problemas:** el modo día quedó apagado "por ahora".

## Build 34 — 2026-10-22
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build24  ·  **Commit de la app:** `277e759c`
- **Qué cambió:**
  - Intro de 4 pantallas de bienvenida y guía "How to use CutSell" con 9 guías y "Try now"; se puede repetir la intro desde Ayuda.
  - En la intro aparece el avatar de IA de la creadora.
  - Teleprompter en la cámara: guion en la barra lateral, se desplaza solo al grabar, velocidad, tamaño, editar, inglés / español.
  - Modo día: Appearance Automático / Oscuro / Claro (editor, cámara, procesando e intro siguen oscuros).
- **Pantallas nuevas o cambiadas:** Intro, guía de uso, Cámara (teleprompter), Perfil (Appearance), Plan.
- **Pendiente o con problemas:** el modo día se apagó en el build 35.

## Build 33 — 2026-10-22
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build24  ·  **Commit de la app:** `8eefff75`
- **Qué cambió:**
  - Toda la app en español: Language (Automatic · English · Español), cambia al instante; días, horas y fechas en el idioma de la app.
  - Pestañas en español: Edits → "Editar", You → "Perfil".
  - Menú You como el Figma: resumen (nombre, ediciones del mes), Cuenta y seguridad, Plan y uso, Privacidad, Preferencias, Conexiones, Ayuda y legal.
  - Preferencias: idioma, apariencia, vibración, cámara y exportación, avisos ("Time to post" y "Processing complete").
  - Sign in with Apple pide el nombre.
  - Editor: ‹ › solo aparecen cuando el clip tiene keyframes.
- **Pantallas nuevas o cambiadas:** You / Perfil y todas sus páginas; textos de todas las pantallas.
- **Pendiente o con problemas:** "Connections" quedó como "SOON"; Appearance se guarda pero sigue oscuro hasta que exista la paleta clara.

## Build 32 — 2026-10-21
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build24  ·  **Commit de la app:** `5d96646d`
- **Qué cambió:**
  - Voice over exactamente como el Figma: hoja debajo del video, cuenta regresiva 3·2·1, onda de sonido; se cierra con X, deslizando o tocando afuera; pregunta "Discard recording?" si hay algo sin guardar.
  - Panel de la voz elegida rehecho: bajar video, limpiar voz, volver a grabar, volumen 0 / 100 / 200 %, borrar.
  - Keyframes tipo CapCut: movimiento suave en todo el video, curvas por cada ◇, ‹ › para ir al anterior / siguiente, Auto Zoom AI.
  - Post to TikTok (desde Export y desde el día del Plan): el video va a Fotos, se copia el texto, se abre TikTok; al volver pregunta "Did you post it?".
  - El "+" de las filas de voz / overlay ya no choca con el borde de recorte.
- **Pantallas nuevas o cambiadas:** Editor (Voice over, keyframes, línea de tiempo), Export, Plan · Día.
- **Pendiente o con problemas:** el envío directo con TikTok Share Kit solo funciona cuando estén puestos los datos de TikTok; la fila "Faceless video" queda escondida hasta que se construya.

## Build 31 — 2026-10-21
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build24  ·  **Commit de la app:** `382668b7`
- **Qué cambió:**
  - Plan · Goal v2: cuántos videos (−/+), horarios para publicar (hasta 8), días, inicio, recordatorio en cada horario, resumen en vivo, "Build my plan".
  - Create = Home Hub · Mix: chips Single · Bulk · Combine y fila de Mix.
  - Menú ••• en Edits: "Personal · no planear" / "Usar en el Plan"; tocar ••• ya no abre el video.
- **Pantallas nuevas o cambiadas:** Plan · Goal, inicio de Create, Edits (menú •••).
- **Pendiente o con problemas:** sin datos

## Build 30 — 2026-10-20
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build24  ·  **Commit de la app:** `77f3dd22`
- **Qué cambió:**
  - Nuevo **Plan my week** (Meta / Semana / Día): This week real, editar y copiar textos, Share to TikTok, guardar, marcar como publicado.
  - Recordatorios "Time to post" que abren su día.
  - Los videos de mañana se exportan de noche con WiFi y cargando.
- **Pantallas nuevas o cambiadas:** Plan, Plan · Semana, Plan · Día.
- **Pendiente o con problemas:** sin datos

## Build 29 — 2026-10-20
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build24  ·  **Commit de la app:** `b418c31d`
- **Qué cambió:**
  - Mix nuevo: Create → configurar Mix, cuántos, procesando en grupo, resultados con código MIX, exportar todos; la voz se sube primero en un solo trabajo.
  - Mix y Bulk pasan a la pestaña Plan (Nuevo Mix, Bulk, En proceso); Create queda para un solo video.
- **Pantallas nuevas o cambiadas:** Plan (inicio), Mix, inicio de Create, Edits · Processing.
- **Pendiente o con problemas:** "This week" quedó como "SOON"; llegó en el build 30.

## Build 28 — 2026-10-20
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build24  ·  **Commit de la app:** `02899145`
- **Qué cambió:**
  - Nueva sección Edits · Products: filtros deslizables, marcas → productos, vista de producto (filtros, cuadrícula, renombrar, elegir, editar varios).
  - Hoja "Which product is this?" y sugerencia de álbum de Fotos.
- **Pantallas nuevas o cambiadas:** Edits · Products, hoja "Which product is this?".
- **Pendiente o con problemas:** sin datos

## Build 27 — 2026-10-19
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build24  ·  **Commit de la app:** `ae01af99`
- **Qué cambió:**
  - Exportar: mensaje claro y "Try again" si no puede empezar, "Retry" en la descarga, texto "Preparing your export…".
  - Se registra cada paso de la exportación para encontrar fallas; ya no hay falsa alarma por la letra de subtítulos.
- **Pantallas nuevas o cambiadas:** Export.
- **Pendiente o con problemas:** sin datos

## Build 26 — 2026-10-19
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build24  ·  **Commit de la app:** `894eca38`
- **Qué cambió:**
  - Cada video de un envío Bulk lleva datos del grupo, para que el servidor ahorre trabajo en ese envío.
- **Pantallas nuevas o cambiadas:** ninguna
- **Pendiente o con problemas:** sin datos

## Build 25 — 2026-10-18
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build24  ·  **Commit de la app:** `b5eeb02b`
- **Qué cambió:**
  - Procesando ya no muestra "Step x of 8" ni puntos (Single, Bulk, Combine).
  - Bulk ya no abre la pantalla de un solo video; solo la hoja del Figma.
- **Pantallas nuevas o cambiadas:** Procesando.
- **Pendiente o con problemas:** sin datos

## Build 24 — 2026-10-18
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build24  ·  **Commit de la app:** `ba4b4e01`
- **Qué cambió:**
  - Procesar en segundo plano: "Continue in background" en cada paso; la subida y el corte siguen en cualquier pestaña.
  - Los trabajos elegidos mientras otro sube esperan su turno ("En cola").
  - Bulk: hoja "Your N videos are being edited" con "Go to Edits" / "Stay here".
  - Edits: Processing · Ready · Drafts · All con números; cada fila con estado y "Retry"; un corte terminado pasa a Ready con "<nombre> is ready · View".
  - Al salir de la app sigue unos 30 s más; al volver, continúa las subidas paradas (solo lo que falta).
  - El chip Bulk ya no abre la galería en modo Single.
- **Pantallas nuevas o cambiadas:** Edits · Processing, inicio de Create (Home Hub), Galería, hoja de Bulk.
- **Pendiente o con problemas:** Bulk todavía mostraba "Step 1 of 8"; se quitó en el build 25.

## Build 23 — 2026-10-18
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build23  ·  **Commit de la app:** `ba4cc251`
- **Qué cambió:**
  - "Audio primero": la voz se saca en el iPhone y se sube primero, el corte empieza con ella y los videos suben después.
  - "iCloud liviano": un video que solo está en iCloud empieza con una copia chica y rápida; el original baja y sube en segundo plano.
  - Máximo 3 partes a la vez (antes se ponían todas y las que esperaban vencían).
  - Diagnóstico con el tiempo de cada paso del servidor.
- **Pantallas nuevas o cambiadas:** Procesando (textos de progreso).
- **Pendiente o con problemas:** "Audio primero" solo se usa si el servidor lo permite; ese cambio del servidor no estaba publicado (rama feat/audio-first).

## Build 22 — 2026-10-18
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-build22  ·  **Commit de la app:** `1c9dc50b`
- **Qué cambió:**
  - Subidas que terminan: con el build 21 la subida se completaba pero el corte nunca empezaba porque iOS dormía la app; ahora termina al reabrir o en segundo plano.
  - "Try again" ya no vuelve a subir todo desde 0.
  - En Combine, cada clip es su propia subida; un clip que falla ya no para a los demás.
  - Se copia el archivo original de Fotos; los códigos reales quedan en Diagnóstico.
- **Pantallas nuevas o cambiadas:** ninguna (cambios internos de la subida).
- **Pendiente o con problemas:** copiar el original hacía que un video editado en Fotos (con canción, recorte o filtro) se subiera sin esos cambios; se arregló en el build 41.

## Build 21 — 2026-10-16
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/figma-part1  ·  **Commit de la app:** `8e67e7ec`
- **Qué cambió:**
  - Subidas que terminan aunque vayan lentas (~1 MB/s) y con CutSell en segundo plano.
  - Cada parte se reintenta sola hasta 3 veces; si pasan 90 s sin avanzar sale un aviso con "Try again", sin cancelar nada.
  - Preparación: videos de menos de 4K se suben tal cual; los otros se achican solo si quedan más livianos.
- **Pantallas nuevas o cambiadas:** Procesando (aviso de subida detenida).
- **Pendiente o con problemas:**
  - Con este build la subida se completaba pero el corte no empezaba si iOS dormía la app; se arregló en el build 22.
  - Había un cambio del servidor preparado y no publicado (necesitaba permiso).

## Build 20 — 2026-10-16
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/figma-part1  ·  **Commit de la app:** `8ed95b4c`
- **Qué cambió:**
  - Las partes del video se suben por una conexión normal con progreso real (el servicio de subida en segundo plano de iOS fallaba cada parte).
- **Pantallas nuevas o cambiadas:** ninguna
- **Pendiente o con problemas:** sin datos

## Build 19 — 2026-10-16
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/figma-part1  ·  **Commit de la app:** `8cd2f22c`
- **Qué cambió:**
  - Un corte nuevo ya no se queda en "Uploading 0 %": el aviso de IA quedaba escondido debajo de la pantalla de subida; ahora sale arriba y antes.
  - Porcentaje real de iCloud, preparación y subida; 3 intentos por pedido y por parte; aviso con el error real y "Try again".
  - Después del cambio de almacenamiento a R2, ninguna parte salía del iPhone (nombres de archivo demasiado largos); arreglado.
  - Diagnóstico de cada paso; el sonido de la app se mezcla con otras apps.
- **Pantallas nuevas o cambiadas:** Aviso de IA, pantalla de subida / Procesando.
- **Pendiente o con problemas:**
  - El servicio de subida en segundo plano fallaba cada parte; se cambió en el build 20.
  - En el iPhone de la Product Owner, con subida lenta (~1 MB/s) la app marcaba falla y cancelaba partes que seguían subiendo; y una grabación de pantalla se agrandaba al prepararla (72 MB → 103 MB). Se arregló en el build 21.

## Build 18 — 2026-10-16
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/figma-part1  ·  **Commit de la app:** `04cfff45`
- **Qué cambió:**
  - Arreglos de lo que falló en un iPhone real con el build 17:
  - Los sonidos ya suenan en la vista previa del iPhone.
  - "Whole video" cambia solo el sonido del video (antes silenciaba todo).
  - Pellizcar, girar y arrastrar para los keyframes ya funciona en el iPhone; arrastrar gana sobre tocar en la línea de tiempo.
  - "Photo" abre las fotos; se usa el selector de fotos del sistema (la galería anterior leía máximo 300).
  - Un overlay recién subido sigue seleccionado; la fila elegida siempre se ve.
  - Diagnóstico escondido con "Send report".
- **Pantallas nuevas o cambiadas:** Editor (línea de tiempo, keyframes, overlays, volumen), Galería, You (Diagnóstico).
- **Pendiente o con problemas:** después del cambio a R2 ninguna parte de video salía del iPhone; se arregló en el build 19.

## Build 17 — 2026-10-16
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/figma-part1  ·  **Commit de la app:** `64e107b4`
- **Qué cambió:**
  - Sonidos de CutSell: se eligen, mueven, cortan, recortan y borran; nunca se agregan mudos.
  - Panel de Volumen por clip o para todo el video, con Silenciar e íconos en la línea de tiempo.
  - "Clean up voice" (limpiar voz) Sí / No con porcentaje.
  - Keyframes tipo CapCut: pellizcar, arrastrar o girar el clip, ◇ para agregar o borrar; Auto Zoom AI.
  - El aviso de IA y la Política de privacidad nombran los servicios de IA usados y el almacenamiento.
- **Pantallas nuevas o cambiadas:** Editor (Sonidos, Volumen, Clean up voice, keyframes), Aviso de IA, Política de privacidad.
- **Pendiente o con problemas:**
  - En un iPhone real los sonidos no se oían en la vista previa, los gestos de keyframes no hacían nada, "Whole video" silenciaba todo y la galería mostraba máximo 300 fotos. Se arregló en el build 18.
  - Faltaba la revisión de ver y escuchar en un iPhone real por la Product Owner.

## Build 16 — 2026-10-15
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/figma-part1  ·  **Commit de la app:** `30e8f9c3`
- **Qué cambió:**
  - Editor v5: barra con Audio, Volumen y Velocidad; paneles arriba de la barra.
  - Overlays con capas, diseños, borde y giro.
  - Voice overs y sonidos de CutSell como clips (cortar, recortar, mover, volumen, bajar el sonido del video, limpiar voz).
  - Velocidad por clip; voice over en 2 pasos con cuenta regresiva; música desde Archivos.
  - Aviso de IA, Política de privacidad y Términos dentro de la app.
- **Pantallas nuevas o cambiadas:** Editor (Audio, Volumen, Velocidad, Overlay, Voice over), Aviso de IA, Política de privacidad, Términos, You.
- **Pendiente o con problemas:** el cambio del servidor para el Editor v5 esperaba aprobación para publicarse (según el documento del Editor v5).

## Build 15 — 2026-10-14
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/figma-part1  ·  **Commit de la app:** `8040c98b`
- **Qué cambió:**
  - Arreglos de lo reportado en el build 14:
  - Un solo encabezado en el editor (antes salía doble).
  - Overlay abre directo las fotos y videos del teléfono; se ve al momento, con % de subida y reintento.
  - B-roll: el "+" de la fila de video abre la galería y lo pone en la pista principal.
  - Mantener presionado y arrastrar clips, voces y overlays, con imanes y vibración; un solo deshacer.
  - Las miniaturas ya no desaparecen.
  - Exportar empieza al tocar, espera lo pendiente, muestra el % real y avisa cuando está listo; si nada cambió, reusa la última exportación.
  - Anillo de Procesando nuevo y nombre del corte en vez del nombre del archivo.
- **Pantallas nuevas o cambiadas:** Editor, Procesando, Export.
- **Pendiente o con problemas:** había cambios del servidor esperando publicarse; uno de ellos: un B-roll mudo o quieto hacía fallar la exportación.

## Build 14 — 2026-10-14
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/figma-part1  ·  **Commit de la app:** `b517efe3`
- **Qué cambió:**
  - Recortar clips por los bordes con manijas blancas (hacia afuera recupera material, hacia adentro acorta); los subtítulos siguen a las palabras.
  - Voice over: aparece al instante al guardar, se sube en segundo plano y se reintenta; una voz nueva va justo después de la que está en el cursor.
  - Las etiquetas "Voiceover N" siempre se leen.
  - Panel de sonido del video debajo de la línea de tiempo.
- **Pantallas nuevas o cambiadas:** Editor (línea de tiempo, Voice over).
- **Pendiente o con problemas:** reportes de este build (encabezado doble, overlay, B-roll, arrastrar, miniaturas que desaparecen, exportar) se arreglaron en el build 15.

## Build 13 — 2026-10-13
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-captions-v2  ·  **Commit de la app:** `993ebbb2`
- **Qué cambió:**
  - Editor más rápido: el video se guarda en el teléfono, abre al momento, la primera imagen sale enseguida.
  - El reproductor se detiene al final del corte.
  - Una sola forma de guardar cada cambio; si hay conflicto reintenta solo y muestra un error sencillo solo tras 2 fallas.
  - Los cortes en Edits quedan precargados para abrir al instante.
- **Pantallas nuevas o cambiadas:** Editor, Edits.
- **Pendiente o con problemas:** sin datos

## Build 12 — 2026-10-13
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-captions-v2  ·  **Commit de la app:** `9b3aae67`
- **Qué cambió:**
  - Rediseño del Editor v4: barra y controles con contorno, menú de calidad, línea de tiempo con íconos por fila.
  - Auto Zoom con keyframes ◇; hoja de voice over combinada; Style = solo Auto Zoom.
  - "Choose your style" manda Overlap y Auto Zoom.
  - Espejo: interruptor en la cámara (apagado al inicio, se recuerda) y espejo por clip en el editor.
  - El menú de subtítulos reemplaza los controles, como el Figma.
- **Pantallas nuevas o cambiadas:** Editor, Cámara, Choose your style.
- **Pendiente o con problemas:** sin datos

## Build 11 — 2026-10-13
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-captions-v2  ·  **Commit de la app:** `d3a7ee26`
- **Qué cambió:**
  - Editor v4 del Figma (aprobado el 13 de octubre): encabezado con el nombre del corte, video más grande, cursor fijo en el medio, zoom con dos dedos.
  - Pista de video con imágenes reales y subtítulos adentro; pista de voice over siempre visible; pista de overlay.
  - Barra: Split, Delete, Mirror, Rotate | Overlay, Voice Over, Captions, Style.
  - Voice over con onda en vivo y "Enhance voice".
  - Arreglos: ya hay sonido al reproducir (el interruptor de silencio lo apagaba); la vista previa ya no queda negra.
- **Pantallas nuevas o cambiadas:** Editor.
- **Pendiente o con problemas:** el panel Style decía que todavía no se aplicaba; en el build 12 pasó a ser solo Auto Zoom.

## Build 10 — 2026-10-13
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-captions-v2  ·  **Commit de la app:** `92d0e94c`
- **Qué cambió:**
  - El B-roll se ve como bloques con nombre en la pista de video; se puede tocar, dividir y borrar.
- **Pantallas nuevas o cambiadas:** Editor.
- **Pendiente o con problemas:** sin datos

## Build 9 — 2026-10-13
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-captions-v2  ·  **Commit de la app:** `b3a4572c`
- **Qué cambió:**
  - Editor v2 del Figma reemplaza el editor viejo en lista: barra de arriba, video con borde de marca, pistas Video / Voiceover / Overlay, barra Split · Delete · Overlay · Voice Over · Captions.
  - Nombres de corte legibles y renombrables ("Cut 13 Oct") en vez de nombres de archivo.
  - Arreglos de diseño (fila de tiempo, etiquetas en una línea, avisos a todo lo ancho).
- **Pantallas nuevas o cambiadas:** Editor.
- **Pendiente o con problemas:** sin datos

## Build 8 — 2026-10-12
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-captions-v2  ·  **Commit de la app:** `2356d0c2`
- **Qué cambió:**
  - Arreglos tras la revisión de la Product Owner en su iPhone: los botones del editor se salían de la pantalla (ahora la barra se desliza); una sola barra de tiempo; sin Deshacer / Rehacer flotantes.
  - Los clips muestran una imagen real del video.
  - Se usa el nombre del video en vez de "Untitled Cut".
  - Edits y Recent cuts siguen los cortes hasta que están listos (punto verde) y muestran miniatura real.
  - Home Hub: contador de cortes del mes / 30.
- **Pantallas nuevas o cambiadas:** Editor, Edits, inicio de Create (Home Hub).
- **Pendiente o con problemas:** el límite de 30 por mes solo se muestra; no se aplica.

## Build 7 — 2026-10-12
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-captions-v2  ·  **Commit de la app:** `83d0c51e`
- **Qué cambió:**
  - El editor por fin carga el borrador (en los builds 5 y 6 la carga se cortaba y se quedaba en "Loading timeline…").
  - Ready: "YOU JUST SAVED" y el tiempo total de edición ahorrado por la cuenta.
- **Pantallas nuevas o cambiadas:** Editor, Ready.
- **Pendiente o con problemas:** sin datos

## Build 6 — 2026-10-12
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-captions-v2  ·  **Commit de la app:** `528e70d2`
- **Qué cambió:**
  - Create abre en el Home Hub: subir videos (Single / Bulk / Combine), grabar con CutSell, proyecto Voice Over (próximamente), cortes recientes.
  - Procesando con el progreso real del servidor; "Continue in background" y aviso cuando el corte está listo.
  - Pantalla Ready: primera imagen, metraje, clips usados, "Review & edit" y "Export video".
  - Arreglos de revisión: mientras sube no se puede salir; se limpian errores viejos.
- **Pantallas nuevas o cambiadas:** inicio de Create (Home Hub), Procesando, Ready, Edits.
- **Pendiente o con problemas:**
  - El editor no cargaba el borrador; se arregló en el build 7.
  - "Voice Over project" quedó como próximamente; el aviso de listo sale dentro de CutSell (todavía no había avisos del servidor).

## Build 5 — 2026-10-12
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-captions-v2  ·  **Commit de la app:** `f113e707`
- **Qué cambió:**
  - Arreglo: en los builds 3 y 4 ningún video se subía desde el iPhone (el almacenamiento rechazaba la subida), así que no había corte ni nada que abrir.
  - Un proyecto cuya subida no terminó dice "This video didn't finish uploading" con "Resume upload".
- **Pantallas nuevas o cambiadas:** Edits (proyecto sin terminar de subir).
- **Pendiente o con problemas:** el editor no cargaba el borrador; se arregló en el build 7.

## Build 4 — 2026-10-12
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-captions-v2  ·  **Commit de la app:** `f2bcf167`
- **Qué cambió:**
  - Diseño Figma parte 1: colores, letra Inter y componentes.
  - Pestañas Create · Edits · Plan · You; la app abre en Create (cámara).
  - Cámara, galería Single / Bulk / Combine y hoja de estilo.
  - Pantallas de permisos y de problemas; cuadrícula de Edits con filtros All / Ready / Drafts.
  - You con el botón real de Sign in with Apple.
  - Arreglos de la revisión independiente (no decir "guardado" si no se guardó, temporizador de grabar, permisos).
- **Pantallas nuevas o cambiadas:** barra de pestañas, Cámara, Galería, Choose your style, permisos, problemas, Edits, You.
- **Pendiente o con problemas:**
  - Ningún video se subía desde el iPhone; se arregló en el build 5.
  - Los límites de 10 minutos / 1 GB del Figma esperan a la Product Owner.

## Build 3 — 2026-10-12
- **Resultado:** subido a TestFlight
- **Rama (según el historial de git):** feature/ios-captions-v2  ·  **Commit de la app:** `3e3c6814`  ·  **Commit del pedido a TestFlight:** `9572ff80`
- **Qué cambió:**
  - Primer build que llegó a TestFlight. Incluye todo lo hecho antes:
  - Subtítulos v2: se ven sobre el video al editar; panel con Classic / Highlight / Box / Yellow, 9 letras y colores; arrastrar para mover y pellizcar para cambiar el tamaño.
  - Sign in with Apple (guarda los proyectos de invitado), cerrar sesión, borrar cuenta y pantalla de bienvenida.
  - Voice over grabado con el micrófono.
  - Textos de permisos (micrófono, fotos, cámara) en inglés y español.
  - Proceso de subida manual a TestFlight (solo pruebas internas).
- **Pantallas nuevas o cambiadas:** Editor (panel de subtítulos), Voice over, menú de perfil, Bienvenida.
- **Pendiente o con problemas:** ningún video se subía desde el iPhone; se arregló en el build 5.

## Build 2 — 2026-10-12
- **Resultado:** falló (no llegó a TestFlight)
- **Rama (según el historial de git):** feature/ios-captions-v2  ·  **Commit de la app:** `d90bfc50`  ·  **Commit del pedido a TestFlight:** `3e3c6814`
- **Qué cambió:**
  - Segundo intento con el mismo código del build 1, con un cambio en la firma del proceso de build.
- **Pantallas nuevas o cambiadas:** ninguna (no llegó a TestFlight).
- **Pendiente o con problemas:** la subida falló; el build 3 (un minuto después) sí llegó, con otro ajuste de la firma.

## Build 1 — 2026-10-12
- **Resultado:** falló (no llegó a TestFlight)
- **Rama (según el historial de git):** feature/ios-captions-v2  ·  **Commit de la app:** `d90bfc50`
- **Qué cambió:**
  - Primer intento del proceso de subida a TestFlight (solo cambios del proceso de build y textos de permisos).
- **Pantallas nuevas o cambiadas:** ninguna (no llegó a TestFlight).
- **Pendiente o con problemas:** la subida falló; también falló el build 2 y el primero que llegó fue el build 3.
- 5 dic: especificación comercial de Match / Advanced edit en Claude Docs: https://claude.ai/artifact/XXqMA5S4HDSTJuNaoUdRHf . Incluye: anuncio de Cut.ai (Advanced edit por texto, motion graphics, copiar referencia, < 1 min; las metas de Sam quedan fuera por decisión del PO), catálogo de 30 acciones por texto (21 ya existen en el editor), 20 capacidades "estilo Claude Code", motor base de 8 perillas con curvas libres (amplía keyframes.py) + transiciones como código + medición de la referencia, Mi kit, costos (~0.11 USD por Match, ~0.03 por pedido), legal, calidad, fases y 10 decisiones pendientes del PO. Sin código.
- 5 dic, PO: "puedes iniciar lo del match". Decisiones tomadas por defecto (las recomendadas, dichas al PO): v1 primero (~2 semanas), referencia solo desde Fotos, Claude Sonnet, cuadro "What do you want?" + Reference, sin música, sin Mi kit, dibujante propio en Modal (sin licencia Remotion).
  - Figma (página 3163:4, sección 11 · Match, y=11430): 3177:75 pestaña Match (Start a match), 3177:147 empezar, 3177:196 listo para enviar (casilla de referencia), 3177:250 Selly trabajando (pasos), 3177:281 resultado (What we did / Couldn't do), 3177:326 Edit con cada gráfico en su línea + "Ask Selly" + "Done · Undo". Copias de pantallas existentes; nada borrado. ESPERA OK del PO.
  - Servidor (rama feat/match-v1, commit d17f0704, NO desplegado): cutsell_worker/advanced_edit.py = catálogo de 20 acciones (quitar, poner de vuelta, reordenar, recortar, dividir, velocidad, sonido de una parte, corregir subtítulo, estilo de subtítulos, textos encima, zoom, quitar zooms, Auto Zoom, rotar, espejo, sonido oficial, volumen, voz limpia), validadas contra el draft real y aplicadas con las funciones del editor en un solo paso; lo inválido se reporta, nunca se adivina. 10 pruebas pasan, sin llamar a Claude.
  - Falta: OK del diseño; OK del gasto de pruebas reales con Claude; endpoint + trabajo en el worker; referencia; plantillas de gráficos; app.
- 5 dic, PO: "ese dibujo de Figma es horrible, bórralo… usas el logo viejo… debe ser como Claude móvil (chat)". Borrados (pedido del PO) los 6 cuadros Match v1 de hoy (3177:75/147/196/250/281/326). Nuevo Match v2 tipo chat, marca CutSell: 3181:75 inicio (Selly + "What should we make?" + caja escribir/hablar), 3181:94 video + referencia adjuntos + pedido, 3181:126 Selly trabajando dentro del chat (pasos), 3181:164 listo (video, What I did, Couldn't do, ideas de cambios, Undo). Selly va como espacio marcado: no se pudo subir la imagen a Figma (mcp.figma.com bloqueado desde la nube y desde la Mac); se mandó selly_cut.png al PO para arrastrarla. ESPERA OK.
- 5 dic, PO aprobó Match v2 (frase final "Hi, I'm Selly / What's on your mind?"; frases descartadas: "What should we make?" (de Cut.ai), "What are we selling today?", "Your video. Your style…", "Drop your video and a style you love…"). PO: "ok" a desplegar y al gasto por uso (~3 centavos por pedido).
  - Servidor: feat/simple-engine-v1 -> 612abce2 (POST /v1/match/requests + match_job; límite 30 por hora; capabilities "match"). Modal run 47554309525, Render dep-dca5i9brjlhs738sh7j0 en vivo.
  - App: MatchChatView.swift (pestaña Match = chat con Selly; + video / + referencia; escribir o mantener el micrófono para hablar; corte limpio + pedido escrito; Selly trabajando con pasos y %; resultado con video, Open in Edit, Save video, What I did, Couldn't do, ideas; historial). Permiso nuevo NSSpeechRecognitionUsageDescription. Referencia: Selly dice "coming soon" (bloque 2).
  - TestFlight build 131 VALID (run 47555831895, commit e18e0824). Captura del simulador (match.png) igual a Figma; Selly no sale en el simulador (no baja los videos de diseño).
  - Pendiente: el PO prueba en el iPhone; bloque 2 (copiar referencia).

- 5 dic, PO probó el build 131 en el iPhone: "no adjunta otro video en referencia ni manda nada… en el video hay una raya… sale el muñeco con sombras azules".
  - Diagnóstico: los registros de Render (CutSell/131, 19:26-19:29 UTC) muestran solo GET; ninguna subida ni POST de Match, así que el envío nunca empezó. Causa más probable: copiar el video desde Fotos/iCloud tardaba sin mostrar nada y un error se tragaba en silencio (`try?`); mientras no terminaba, el botón Enviar estaba apagado sin decir por qué. La raya: a Selly le faltaban los bordes suaves de la Home (se veía la orilla del video). Las sombras azules: el recorte de fondo dejaba la sombra del piso del video original (azul) como manchas sobre el fondo morado-claro de Match (reproducido en la nube con el último cuadro de selly_home_v3.mp4).
  - Arreglo (commit 9414380b, rama feature/shop-board): al elegir video o referencia la tarjeta sale al instante con "Getting it… %"; si falla dice por qué; Enviar siempre responde (si falta algo lo dice arriba de la caja); la galería abre después de cerrar el menú "+"; Selly con los mismos bordes suaves que la Home y sombras convertidas a negro transparente (solo en Match; la Home no cambia). Prueba nueva testNeutralShadowsAreBlackNotBlue. Registros nuevos en el iPhone: match_send_tapped, match_attach_*.
  - ESPERA: pruebas en CI + capturas; luego OK del PO para el build 132.
- 5 dic, PO: "y por qué no construiste todo?… todo, que sí, completa todo". Construido (servidor en la rama feat/match-v1 del worktree, SIN desplegar; app en feature/shop-board, SIN TestFlight):
  - Motor de 8 perillas (keyframes.py + render.py): además de zoom/posición/giro → inclinación 3D (tilt_x/y con perspectiva), desenfoque (por pasos), opacidad, brillo, temblor (shake + velocidad); curvas nuevas: hold (golpe), bounce, overshoot, bezier libre. Un solo warp de perspectiva por cuadro. Pruebas con render real de ffmpeg (test_cutsell_knob_engine.py).
  - Transiciones (transitions.py): 14 estilos (whip izq/der/arriba, zoom in/out, spin, flash, dip negro/blanco, blur, glitch, flip, punch, shake) + "custom" que Claude escribe con las perillas. Van a los dos lados del corte: el video NO cambia de duración. Se suman encima del encuadre de ella. Honesto: un fundido cruzado / cortinilla con las dos imágenes a la vez no se puede sin cambiar la duración (se dice).
  - Acciones nuevas de Advanced edit (catálogo v2): camera (cualquier movimiento con 8 perillas), remove_camera, add/remove_transition, speed_ramp (rampa de velocidad partiendo en pausas), tighten_pauses (ritmo), caption words 1/2/3 (también en el render), add/update/remove_graphic, apply_style, use_kit_file, remove_filter.
  - Bloque 2, copiar referencia (reference_style.py): mide cortes (ffmpeg), zoom de golpe (incluye los que parecen corte), zoom lento, temblor, qué pasa en cada corte (flash/dip/blur/whip/zoom), ritmo de pausas con las palabras de la referencia (Deepgram); Claude ve 16 cuadros y elige SOLO opciones reales de CutSell (estilo y letra de subtítulos, posición, palabras a la vez) y escribe un título NUEVO sobre el tema de ella. Receta validada; se aplica sobre las palabras de ELLA en un solo paso de Undo. Nada del texto ni de las imágenes de la referencia se guarda. API: reference_uri + reference_consent obligatorio + carpeta del proyecto; se guarda la hora del consentimiento. Borrado de la referencia a las 24 h: NO hecho (necesita OK del PO para borrar en R2).
  - Motion graphics (motion_graphics.py): 12 plantillas (precio, oferta, lista, contador, link en bio, tarjeta final, nombre, flecha, sticker, cuenta regresiva, cita, antes/después) + SVG escrito por Claude con lista blanca estricta. Se dibujan con Chromium sin red, revisión automática (visible, dentro del cuadro, no tapa el video; 1 reintento más chico), formato capa de Clon (imagen | silueta) como su propia línea. Cambiar texto: POST /v1/match/graphics (sin Claude, sin costo). Chromium agregado a la imagen del worker de Modal.
  - Mi kit (kit_store.py, /v1/kit): letras, sonidos, música, logo, stickers, filtros de color .cube (lut3d), transiciones con transparencia; casilla de derechos con hora; reglas en palabras (Selly las sigue en cada pedido); estilos guardados ("Guardar como mi estilo"). Quitar un archivo solo lo desvincula (no borra en R2).
  - App: perillas, curvas y transiciones en la vista previa y en la exportación del iPhone con los mismos números del servidor (MatchMotorTests); palabras a la vez; filtro de color en vista previa y exportación; gráficos se llaman "Graphic N".
  - Figma (página 3163:4, y=11430), ESPERA OK del PO: 3186:75 casilla de referencia, 3186:174 listo con "What I copied" + "Save as my style", 3186:212 Edit con Graphic seleccionado (texto + Update), 3186:533 Profile con fila "My kit", 3186:642 pantalla Mi kit, 3186:820 agregar archivo con casilla de derechos.
  - Falta: pantallas nuevas en la app (después del OK de Figma), despliegue (OK), pruebas reales con Claude/Deepgram (costo), música con licencia (decisión), revisión legal, banco de 20 referencias.
- 5 dic (noche), PO "ok" a: diseños Figma de Match/Mi kit, subir servidor y worker, gasto de pruebas reales, build. (La pregunta de borrar referencias a las 24 h queda SIN activar: borrar en R2 es irreversible y el "ok" fue a una lista; se vuelve a preguntar.)
  - En vivo: Render commit `9ed6642a` (API: /v1/match con referencia, /v1/match/graphics, /v1/kit) y worker de Modal (Chromium + Pillow). Prueba en vivo en Modal (workflow cutsell-match-live-check, rama match-live-check/request): 2 gráficos dibujados; referencia sintética medida (2 cortes, 1 zoom de golpe, flash y blur) y receta de Claude real (copió subtítulos, 2 zooms, 2 flashes); un pedido real (Claude preguntó en qué corte poner el whip). Costo ~0.03 USD.
  - Arreglos por la prueba en vivo: faltaba Pillow en la imagen del worker; una referencia sin subtítulos apagaba los de ella (ahora nunca los apaga).
  - App: pantallas de los Figma 3186:75/174/212/533/642/820 hechas; build 132 en TestFlight (VALID, run 47591343061).
- 6 dic, PO: "necesitamos ampliar las cosas para editar" → "HAZLO TODO". Hecho en código (servidor en worktree feat/match-v1, app en feature/shop-board), SIN desplegar y SIN TestFlight:
  - Ajustes de color de todo el video (exposición, contraste, saturación, temperatura, viñeta): color_adjust.py + acciones color / reset_color; iPhone igual (ColorAdjustValues). Pruebas con render real.
  - Letra de Mi kit en los subtítulos: caption_settings font "kit:<id>" o use_kit_file font. El worker revisa que sea una fuente real (Pillow), la copia al proyecto y guarda caption_font_file {uri, family}. La exportación pone su letra junto a las 33 de CutSell (libass). El iPhone la baja del link firmado, la registra y la dibuja con sus propias medidas. Elegir una letra de CutSell después quita la de ella.
  - Animación de subtítulos (caption_animation): pop (crece de 70% a 100% en 0.12 s), karaoke (las palabras dichas se iluminan y se quedan), typewriter (cada palabra aparece al decirla, sin mover la frase). Servidor (.ass) + iPhone (vista previa y exportación). También en la receta de referencia.
  - Congelar y reversa: acciones freeze {at, seconds} (en la pausa más cercana, el video se alarga) y reverse {clip_id, rewind?}. El worker hace el video con ffmpeg desde el material de ella, lo sube como fuente del proyecto (broll_sources) y el iPhone/la exportación lo tocan como cualquier clip. Si no se puede, se quita y vuelve la parte original.
  - B-roll con sus fotos y videos del proyecto: acción add_broll {media_id, start, end, layout full/top/bottom/left/right/stacked/side_by_side}. Pantalla dividida = layouts stacked / side_by_side que el editor v5 ya tenía (no hace falta Figma nuevo para Match).
  - Transiciones de dos tomas (fundido cruzado, cortinillas y deslizamientos en 4 direcciones): el final de una parte sigue corriendo y la siguiente empieza antes, centrado en el corte; el video NO cambia de duración y el sonido mantiene su corte. Servidor: xfade encima del video unido (render._add_cross_transitions; sin transiciones el comando queda idéntico). iPhone: segunda pista con el material del otro lado, mezclado igual (MatchMotor.crossFrame) en vista previa y exportación.
  - Arreglo encontrado: los logos/stickers .png de Mi kit se copiaban a una carpeta donde la exportación no acepta .png; ahora van a la carpeta de overlays del proyecto.
  - Pruebas: nuevas test_cutsell_caption_animation, test_cutsell_freeze_reverse, test_cutsell_match_broll, más en test_cutsell_kit y test_cutsell_knob_engine (renders reales con ffmpeg). iPhone: MatchMotorTests (fuente de kit, color, transiciones de dos tomas).
  - Pendiente de decisión del PO: música con licencia (precios no públicos: Epidemic Sound API tiene nivel gratis de prueba y precio de producción por ventas; Soundstripe API y Mubert por cotización/planes); green screen (plan: separar a la persona en el iPhone con Apple Vision, gratis; solo en la exportación del iPhone); efectos avanzados; borrar referencias a las 24 h (sigue SIN activar).
- 6 dic (tarde), PO: "sí" a desplegar + prueba en vivo + build; música: "solo la de ella por ahora"; green screen: "sí, constrúyelo".
  - En vivo: Render `410a4032` (dep-dcaos5avcj2c73aneln0) y worker de Modal (run 47673644410). Pruebas del servidor: 9,484 pasan.
  - Prueba en vivo en Modal (run 47673717416, ~0.013 USD): fundido cruzado dibujado (rojo → mezcla → azul), letra de kit leída (Anton), congelar y reversa correctos; un pedido real ("congela 2 s cuando digo 29, karaoke, fundido cruzado, color más cálido"): Claude hizo las 4 cosas, nada pendiente.
  - Build 133 en TestFlight (VALID, run 47673750793): letra de kit, subtítulos animados, color, congelar/reversa, B-roll y pantalla dividida, transiciones de dos tomas.
  - Green screen (después del build 133, SIN desplegar todavía): fondo nuevo detrás de ella (su foto del proyecto o un color), acciones green_screen / remove_green_screen; el iPhone la recorta con Apple Vision (gratis) en vista previa y exportación. El servidor no dibuja el fondo (la app exporta en el iPhone). Servidor: 9,485 pruebas pasan (commit en feat/match-v1). Se despliega junto con el build que lo trae, para que Selly no ofrezca algo que la app aún no dibuja.
- 6 dic, PO "yes": build 134 en TestFlight (VALID, run 47690712651) con green screen; servidor en vivo Render `b898364e` (dep-dcaraem7bikc73dghl1g) + worker de Modal (run 47690709659). Pruebas iPhone verdes (2 pruebas viejas de video se pasaron de tiempo en el simulador y pasaron al repetir). Costo del green screen: 0 (Apple Vision en el iPhone); solo el pedido a Selly (~1-3 centavos).
  - Pregunta abierta al PO: cómo se entera la clienta de las funciones nuevas (1 Selly las sugiere en "ideas", 2 ejemplos al abrir Match → Figma, 3 botones en el editor → Figma).
- 6 dic, PO: grabar la página web como B-roll → NO (las clientas son afiliadas; TikTok Shop ya pone el link). B-roll / escenas con IA (OpenAI, Higgsfield) → "todavía no" (no construir, no gastar). Ideas que quedan propuestas: variaciones del gancho, relleno con desenfoque, revisar si la exportación iguala el volumen.
- 6 dic, PO "ok" al Auto-anuncio (idea sacada del "Claude Edit Playbook" de Mr. Paid Social: una tarjeta animada por frase, sonidos en la palabra exacta, barra de progreso, versiones del gancho). Figma (página 3163:4, y=12574): 3188:219 "Auto-anuncio · tarjetas por frase", 8 tarjetas: 3188:95 número que sube, 3188:108 antes/después, 3188:127 lista tachada, 3188:146 palabra gigante, 3188:154 prueba social, 3188:168 llamado a la acción de afiliada (canasta naranja), 3188:185 capa que retiene, 3188:196 los 4 encuadres. Nada borrado. ESPERA OK del PO antes de programar. Sin ElevenLabs ni capturas de la marca (afiliadas); sonidos de nuestra biblioteca; colores de la foto de SU producto.
- 6 dic, PO: color de la app. Prueba en Figma (página 3163:4, y≈13788): 3189:95 copia actual (morado), 3189:177 azul del ícono del carrito, 3192:99 ELEGIDA: degradado azul profundo #0B23A8 → azul del ícono #1B46FA (0.40) → #2E7AFF (0.75) → #D1E5FF (abajo, claro suave), lo morado (#7A5CFF/#8C4DFF) pasa a #1B46FA, íconos de productos al 10 % (guitarra, bolsa, cartera, pintalabios, cámara, tenis, tacón, lentes, $, etiqueta), y vuelven las pastillas "● Record" / "↑ Upload" de antes (tamaño original). El PO probó más claro abajo y botones 25 % más grandes y eligió quedarse con esta. Falta: pasar el azul a las demás pantallas en Figma y su OK antes de tocar la app.
- 6 dic, PO "está bien": en 3192:99 las pastillas Record / Upload bajaron a y=584 (antes 524); el ícono del tenis se movió para no quedar detrás de Upload. Inicio azul APROBADO en Figma. Siguiente: el mismo azul en las demás pantallas (Figma) → OK del PO → app.
- 6 dic, menú Create with (Figma, todo copias nuevas, nada borrado): 3196:101 azul (vertical), 3197:101 horizontal con carrusel (PO: no), 3198:101 compacto 3x2 (PO: no), 3199:101 LISTA un modo por línea sin scroll + fila nueva "Green screen" NEW (3200:2) entre Clone y Sales Mix — la que sigue en revisión. Las imágenes de cada modo son las card_*.png que ya existen (en Figma salen vacías); la de Green screen NO existe (hacerla necesita OK si es con Higgsfield). PO "ok": Split se queda DENTRO de Clon (pestaña Clone / Split, Figma 3176:75 / 3176:122), no fila propia; sigue sin programar.
- 6 dic, PO "hagamos todos los cambios juntos" → todo diseñado en Figma (copias, nada borrado), ESPERA OK antes de programar:
  1. AZUL en todas: fila "AZUL · todas las pantallas" (y≈15892): Match 3201:102/121/217/253/289/388, editor 3201:426, Perfil 3201:525, Mi kit 3201:634/726. Morado → #1B46FA; claros morados → claros azules; anillos de colores sin tocar. Primera fila del Auto-anuncio (3188:219) también pasada a azul.
  2. GREEN SCREEN como modo: 3201:837 inicio (Mis fotos / Colores, elige fondo, consejos, "Choose your video"); 3201:885 editor con panel "Background" (Off / Your photo / Color, Apply). Falta la imagen de Selly del modo (no existe; con Higgsfield necesita OK de costo).
  3. AUTO-ANUNCIO parte 2: 3202:239 (y≈18160): tarjetas 9 problema→solución, 10 3 beneficios, 11 paso a paso, 12 su frase como cita, 13 pregunta gancho, 14 Selly pregunta 3 datos del producto (una vez, se guarda en Mi kit), 15 lista de tomas antes de grabar.
  4. MATCH: 3202:263 botón "+ New" (otra conversación con otro video); 3202:303 hoja al adjuntar un 2º video: "Edit this new video" / "Add it to my video" / Cancel.
- 7 dic, PO "ok" a ~3 créditos: imagen de Selly para el modo Green screen. Referencia: la tarjeta Create aprobada (job ec7251ca). Higgsfield usó gpt_image_2_6 (0.75 c/u), 2 versiones: jobs 7a9985b8-7104-4d7b-b287-ec61e2cd32c2 y 9ed15a06-1d8b-4cdc-a947-1402d40fb7f6. Gastado 1.5 créditos (quedan 23.5). Claude no puede bajarlas (el proxy bloquea el dominio de Higgsfield): el PO elige una y la manda/arrastra a Figma. Archivo final para R2: card_greenscreen.png.
- 7 dic, PO eligió la imagen de Selly para Green screen (la de la playa, Selly robot con control remoto). Guardada localmente como card_greenscreen.png (1024×1024); NO va al repo (repo público). Subirla a Figma desde aquí falló (el proxy bloquea mcp.figma.com) → el PO la arrastra a la fila Green screen (3200:3). Ojo: el marco de la imagen es morado (cuadro redondeado lila); con el azul nuevo puede chocar.
- 7 dic, PO "OK" 0.75 créditos: versión de la imagen Green screen con fondo azul (en vez del marco lila). La imagen elegida se subió a Higgsfield por el widget de subida (media 54fd2d19-a33f-4425-be1e-f8e083ca972b; desde el servidor la conexión a Higgsfield/Figma da 403). Job ab5fdc71-5535-48c8-ba3a-ec039252f12a (gpt_image_2_6, 0.75 créditos).
- 7 dic, PO: el fondo azul da igual porque las demás tarjetas tienen fondos pastel distintos. Se usa la versión LILA elegida (no la azul, job ab5fdc71), RECORTADA sin la "burbuja" (marco de ícono que la IA agregó): card_greenscreen_recortada.png 789×591 (4:3, como las otras tarjetas). Recorte local, 0 créditos. Para R2 como card_greenscreen.png al construir el modo.
- 7 dic, PO "si" a construir TODO lo aprobado junto. Hecho en ramas (feature/shop-board y feat/match-v1), SIN desplegar y SIN TestFlight (espera OK del PO):
  - iPhone: azul en toda la app (morado #7A5CFF/#8C4DFF/#7C3AED → #1B46FA y sus claros a claros azules, 25 archivos); inicio con el degradado ELEGIDO (3192:99), íconos de pintalabios y cámara, pastillas Record / Upload (100×34) más abajo.
  - Menú Create with en LISTA, un modo por línea, sin scroll (3199:101), con la fila nueva Green screen (NEW) después de Clone. La imagen card_greenscreen.png NO está todavía en R2: la conexión de AWS pidió volver a iniciar sesión; mientras tanto la fila sale con su color pastel.
  - Modo Green screen: pantalla de inicio (3201:837: Mis fotos / Colores, 4 consejos, "Choose your video"), después Record o Upload. El fondo viaja con el proyecto y el editor lo pone al abrir el corte (sube la foto .jpg al proyecto). Panel "Background" en el editor (3201:885: Off / Your photo / Color, Apply), se abre desde Overlay → "Background". Falta en Figma (lo hice igual que Mis fotos, para revisar): el contenido de la pestaña Colores (blanco, negro, azul, rosa) y cómo se llega al panel Background.
  - Match: botón "+ New" (3202:263) y la hoja del 2º video (3202:303). Antes un 2º video se ignoraba sin avisar. "Add it to my video" lo sube al proyecto y Selly lo pone como B-roll (servidor: added_video_uri, comprobado que es del mismo usuario y proyecto).
  - Auto-anuncio (servidor auto_ad.py): Claude escribe el guion de tarjetas desde las palabras de ella; reglas fijas en código: 1 tarjeta cada 3 s como mínimo, máx. 10, palabra gigante máx. 3, números SOLO si ella los dijo o los escribió en las 3 preguntas, la cita con sus palabras exactas, la pregunta gancho solo en los primeros 2 s, el llamado a la acción (precio + "Toca la canasta naranja" + flecha hacia abajo a la izquierda) en los últimos 3 s. 8 plantillas nuevas (lista tachada, palabra gigante, prueba social, llamado de afiliada, problema→solución, 3 beneficios, paso a paso, pregunta gancho), dibujadas y revisadas aquí. Encuadres: tarjeta arriba / ella abajo (la imagen de ella baja 22 %), cerca de su cara (zoom 1.35), cita sobre su video oscurecido. Capa que retiene: subtítulos karaoke, barra de progreso (servidor + vista previa + exportación del iPhone), zooms de golpe en palabras fuertes (máx. 6). Sonidos: la biblioteca solo tiene tap/good/glass/wrong… (NO hay whoosh, cha-ching ni golpe grave): se usa el más parecido.
  - Se pide en Match escribiendo "haz mi anuncio" / "make my ad". Las 3 preguntas de Selly (14) salen una vez por producto y se guardan en Mi kit (PUT /v1/kit/products). La lista de tomas (15) sale al tocar Record (Clean Cut y Green screen) con "No mostrar otra vez".
  - Pendiente: dinero en verde/rojo dentro del karaoke (no hecho); colores de la foto de su producto (no hecho, usa el azul); prueba en vivo del Auto-anuncio en Modal (~1-3 centavos de Claude) espera OK.
  - Pruebas: servidor test_cutsell_auto_ad (6) + match_broll (2 nuevas); iPhone GreenScreenFlowTests + menú actualizado.
- 7 dic, PO OK (prueba en vivo + desplegar + TestFlight):
  - Servidor en vivo: Render `b8e9d905` (dep-dcbdukjm8hqs73f86rig) + worker de Modal (run 47867401077).
  - Prueba en vivo en Modal (run 47870054844, ~0.016 USD): las 8 tarjetas nuevas se dibujan bien; el Auto-anuncio con Claude de verdad puso 2 tarjetas en el video de prueba de 13 s (número que sube + llamado de afiliada), barra de progreso activa, nada inventado, nada fallido.
  - Build 135 en TestFlight (VALID, run 47867495203; la primera vez GitHub no dio Mac, se repitió).
  - Sigue pendiente: subir card_greenscreen.png a R2 (AWS pide iniciar sesión de nuevo); capturas del build para comparar con Figma.
- 7 dic, PO probó el build 135 en su iPhone:
  - "Create with": volver a los CUADROS con imágenes (como antes), en el azul. Hecho: tarjeta grande Clean Cut + cuadrícula de 2, con Green screen; la hoja va sobre el degradado azul del inicio; las imágenes ya no se salen de su cuadro (se recortan a su caja).
  - Imagen del menú Green screen: subida a S3 y copiada a R2 (run 47879216593).
  - Selly "en sombra, frizado, con transparencias": los videos se hicieron sobre el fondo morado viejo y la app quitaba el fondo por color. Ahora hay un recorte real hecho una sola vez aquí (rembg isnet, gratis): 9 videos `<nombre>_alpha.mp4` (imagen | máscara lado a lado) y 9 imágenes `<nombre>_cut.png`. Subidos en un .tar a S3 y copiados a R2 (46 archivos, todos OK; nada borrado). La app los usa cuando están; si no, el recorte por color de antes. Se corta el "velo" débil (máscara < 25 %).
  - Arranque: se queda 1.8 s (se ve el carrito llegar, frenar y los puntos), fondo azul claro; la pantalla de arranque de iOS pasa de blanco a #E3EAFF.
  - Match: mismo fondo que el inicio (degradado azul + íconos de productos), pedido del PO (en Figma 3201:102 era liso).
  - Más morados que quedaban → azul (degradados de botones #6A45E8, Sales Mix #9B6BFF, lilas claros); pastillas Record/Upload en Plus Jakarta Bold 14, radio 18.
  - Pruebas iPhone verdes (commit 30ca48cc). Falta OK del PO para el build 136.
- 7 dic, PO vio errores en el recorte v1 (brazo de Selly transparente en los acercamientos, panel de vidrio en Weekly planner, etiquetas de Sales Mix desvanecidas, reflejos bajo los pies, el Green screen recortado). Recorte v2: el de rembg + el recorte por color de la fila (sin sombras) + el color del cuerpo de Selly, solo en piezas que tocan lo que rembg ya vio (así entran el brazo y los productos, y se quedan fuera brillos y reflejos). Nombres nuevos `_alpha2.mp4` / `_cut2.png` (los v1 quedan en R2 sin uso, nada borrado; run 47905010573, 63 archivos OK). La tarjeta Green screen se muestra entera con esquinas redondeadas (es una escena). Quedan en morado, porque así son los videos: las rayas de movimiento de Sales Mix y el encabezado del Weekly planner.
- 7 dic, PO "si": build 136 en TestFlight (run 47908726159) con: menú en cuadros sobre el azul, Match con el fondo del inicio, arranque de 1.8 s en azul, recorte v2 de Selly, más morados → azul, pastillas Record/Upload como Figma, imagen del Green screen.
- 7 dic, PO: "eliminemos clon (es horrible)... ponemos Split/Duet screen donde una persona se puede grabar en el mismo espacio haciendo cosas diferentes". Hecho (sin build todavía):
  - Figma: copias nuevas 3212:2 (inicio "Split screen" NEW, sin pestaña Clone, azul) y 3212:46 (grabar parte 2 de 2), a partir de 3176:75 / 3176:122 (no se borró nada).
  - App: "Split screen" reemplaza a Clon en el menú (misma imagen y animación de Selly, etiqueta NEW, frase "Duet with yourself: 2, 3 or 4 parts") y en el botón de la cámara ("Split"). Diseños: 2 lado a lado, 2 arriba/abajo, 3, 4. Se graba parte por parte con la cámara (frontal o trasera); las partes ya grabadas se ven tenues en su lugar y se oyen con audífonos. El iPhone une las partes (cada una llena su cuadro, dura lo de la más larga, sonido de todas) y va sin corte automático (como Clon: video entero + subtítulos). Funciona en todos los iPhone (no necesita AR).
  - El código de Clon se queda en el proyecto sin entrada (no se borra).
  - Pruebas iPhone verdes (SplitScreenTests + menú). Captura del simulador igual a Figma 3212:2.
- 7 dic, PO mandó un video de referencia (vestido: izquierda "my dress is so boring..", derecha "LET ME STYLE YOU!"): el efecto es UN solo cuarto, sin línea visible. Cambio: en 2 lado a lado y 3, cada parte muestra SU franja de la misma imagen de la cámara (teléfono quieto), no una imagen centrada; tras la parte 1 se bloquean luz, color y foco para que las franjas peguen; al grabar se ve la parte anterior exactamente donde quedará. Arriba/abajo y 4 siguen con cada parte entera en su cuadro. Pruebas iPhone verdes (d8c33b58). Los textos de arriba de cada lado se ponen en Edit (Text).
- 7 dic, PO "ok": build 137 en TestFlight (run 47965625501) con Split screen (reemplaza a Clon, efecto de un solo cuarto lado a lado).
- 8 dic, PO aprobó el diseño Green screen v3 ("si no lleva captions... diseño ok"). Programado en ramas (sin deploy, sin build):
  - Figma (copias nuevas, nada borrado): cámara 3221:2, editor 3223:2 / 3223:60, Export 3226:2, aviso 3225:2. Viejas marcadas "YA NO SE USA": 3215:2, 3215:89, 3215:144, 3222:2.
  - iPhone (feature/shop-board 34cdf813): tocar Green screen en Create with abre su cámara directo. Bandeja Photos / Videos / Off con "+" (fotos o videos de su galería); se ve en vivo sobre el fondo (recorte de Apple en el iPhone, gratis). Barra de la cámara de siempre (Flip, Flash, Grid, Mirror, Script, Speed) + Edge (borde más nítido) + BG sound (el sonido del video de fondo va en el video final; en la cámara no suena para que el micrófono no lo grabe). Upload junto a grabar. Se graba SU cámara tal cual; el fondo se dibuja en Edit (se puede cambiar).
  - Va directo a Edit: sin Clean Cut y sin subtítulos (ruta de Clon con una sola capa, `captions: false` → el servidor no escucha nada, sin costo de ASR). La pantalla de proceso abre el editor sola cuando está listo.
  - Editor: botón propio "Green screen" en la barra (en los videos de Green screen no hay Captions; en los demás la barra tiene Captions + Green screen). Un solo panel: Off / Photos / Videos, Reset, Done y la rayita para deslizar abajo. Con el panel abierto: dedito "Touch to move"; un dedo la mueve, dos dedos la agrandan/achican y la giran; la vista previa la sigue en vivo y al soltar se guarda (un paso de deshacer). Solo se mueve ella, nunca su cuarto.
  - Fondo de video: se repite en loop en la vista previa y en el export del iPhone; su sonido solo si BG sound está prendido.
  - Export en estos videos: "Export & post" abre la pantalla de export de siempre (TikTok, Share, Fotos); "Save as B-roll" lo guarda en Fotos y sale "Saved to your Photos".
  - Servidor (feat/match-v1 be415d46, NO desplegado): el fondo acepta `{kind: video, uri .mp4/.mov, sound}`, `person {x, y, scale, rotation}` (con límites) y `edge: sharp`; `/v1/clones/jobs` acepta `captions: false`.
  - Pruebas: iPhone 186 verdes (run 48063667503, incluye GreenScreenV3Tests 7); servidor 10 494 verdes, los 8 que fallan son de los 3 archivos que ya fallaban antes (render metadata / Modal parity).
  - Para probarlo en el iPhone hace falta: 1) desplegar el servidor (si no, guardar un fondo de video o moverse da error), 2) build nuevo. Cada uno espera OK del PO.
- 8 dic, PO "ok": servidor en vivo con Green screen v3 (Render `be415d46`, dep-dcc21i68bjmc73amnq20 + worker de Modal run 48092750409) y build 138 en TestFlight (VALID, run 48092892370) con Green screen v3 + borde suave del recorte + sin "Free". Falta que el PO lo pruebe en su iPhone (cámara con fondo en vivo, editor, mover con los dedos, Export).
- 8 dic, PO probó el build 138: el fondo en vivo funciona; el menú de abajo de la cámara quedaba cortado y no se movía. Causa: la imagen de la cámara a pantalla completa agrandaba la pila de la pantalla y empujaba la bandeja fuera. Arreglo (3e96923c): la pantalla se mide al tamaño exacto del iPhone; la bandeja tiene rayita y se desliza abajo (queda una barrita "Fondos") y arriba (o se toca). Captura del simulador: bandeja completa. Pruebas iPhone verdes (run 48097352980). Espera OK para el build 139.
- 8 dic, PO "si": build 139 en TestFlight (VALID 12:50, run 48121019826) con el arreglo de la bandeja de la cámara green screen.
- 8 dic: build 140 en TestFlight (VALID 14:32, run 48137972576). Cámara green screen: el menú de fondos baja solo al elegir uno; el botón Upload abre la galería para poner una foto o video DETRÁS de ella (la bandeja ya no tiene "+"); aviso "Pick a background, then record".
- 8 dic, costos (PO: "esto se tendría que poner en los costos"): un video green screen subido a la nube cuesta ~0.3 centavos el primer mes (R2 ~0.2 ¢/mes por ~150 MB guardados + ~0.1 ¢ del proceso sin IA) y el guardado se acumula mientras no se borre. Ideas para bajarlo (pendiente de decisión del PO, "lo vemos luego"): 1) editor sencillo todo en el iPhone (0 costo, sin Text/Audio/Overlay/Style), 2) borrar la copia en la nube unos días después del export (requiere permiso de borrado), 3) según el plan del cliente (hoy hay un solo plan; los planes los define el PO).
- 8 dic, servidor NO desplegado: e92f055c (feat/match-v1) hace que green screen no dependa nunca de los minutos del mes (límite aparte de 30 por hora). Espera OK.
- 8 dic, PO ("el menú en la cámara sigue ahí"): la cámara green screen ya NO tiene menú de fondos; Upload abre la galería y lo elegido queda detrás de ella; aviso "Upload your background, then record". Cambiar o quitar el fondo: en el editor (botón Green screen). Pruebas iPhone verdes (run 48156934457, 6dfcf049; se quitó un test de Vision que se colgaba en el simulador lento). Espera OK para el build 141.
- 8 dic, PO "SI CLARO": build 141 en TestFlight (VALID 16:51, run 48166735828) con la cámara green screen sin menú de fondos.
- 8 dic, subidas lentas en green screen (PO): la galería ya no re-codifica (preferredItemEncoding .current), las fotos se achican con ImageIO fuera del hilo principal, los videos de fondo guardan una copia liviana 720p de máx. 60 s (sube y se reproduce rápido, cuesta menos), ruedita mientras entra.
- 8 dic, Split screen v2 (PO "si" al diseño Figma 3228:2 / 3228:28): al terminar la última parte sale "Ajusta tus partes": tocar una parte y moverla / acercarla / girarla dentro de su cuadro, Reset, "‹" vuelve a grabar; abajo "Clean Cut" (pasa por Clean Cut como cualquier grabación) o "Directo a editar" (como antes). Las partes movidas se unen en el iPhone con un compositor propio (cada parte nunca sale de su cuadro; una parte que termina se queda en su último cuadro). La vista usa la forma real del video 9:16 (Figma dibuja el área un poco más ancha). Pruebas iPhone verdes (run 48174283836, e17b1e15). Espera OK para el build 142.
- 8 dic, PO "si": build 142 en TestFlight (VALID 20:01, run 48198686365): Split screen v2 (ajustar partes + Clean Cut / Directo a editar) y subidas de green screen más rápidas.
- 8 dic, Shop Board (PO: "no se logra separar una por una"): una foto con varios productos da un item por producto -- las instancias de Vision una por una, piezas que no se tocan se separan, migajas fuera, en orden de lectura, máx. 12. Productos que se tocan o se enciman pueden salir juntos (probar con fotos reales). Pruebas iPhone verdes (run 48207319841, 14d71810). Espera OK para el build 143.
- 9 dic, prueba de generación de imágenes (PO "si", presupuesto < US$0.50): foto de los cojines de osos (foto pública del listado), 3 escenas (biblioteca con chimenea, recámara navideña, foto de estudio). Workflow cutsell-imgtest en la rama probe/image-gen; llaves de los secretos, nunca impresas; resultados cifrados con la llave pública de la sesión (rama probe/image-gen-result, solo cifrado; nada visible en el repo público).
  - Google Nano Banana 2.1 (gemini-nano-banana-2.1): 3/3 bien, ~10 s cada una, US$0.0336 cada una; los 4 cojines salen iguales (tartanes, terciopelo, ositos bordados), escenas realistas.
  - OpenAI: el proyecto no tiene acceso a gpt-image-2 (403; suele pedir verificar la organización en OpenAI); gpt-image-1.5 y gpt-image-1-mini ya no existen (400). Nada cobrado.
  - Gasto: 5 imágenes de Google = ~US$0.17 (3 de la prueba + 2 por un error mío: el archivo que mueve los resultados también disparó la prueba; la cancelé al segundo y ya no la dispara).
- 9 dic, prueba de link de Amazon (B0HCNFB3PV, gratis): desde un servidor (GitHub) Amazon responde con el control de robots (captcha): 0 fotos, sin nombre ni precio. Desde aquí tampoco (Amazon no permite lectores automáticos). Propuesta: leerlo en el iPhone con un navegador interno (WKWebView, como una persona) o la API oficial de afiliados de Amazon.
- 9 dic, PO ("vamos a construirlo para un build prueba"): Shop Board → Add products tiene una tarjeta nueva "Paste an Amazon link" (Pega un link de Amazon). La clienta pega su link (amzn.to o el largo con su tag de afiliado); el iPhone lo abre en un navegador interno oculto (como una persona, sin servidor, $0) y trae nombre, precio y fotos del producto (sin repetir la misma foto en varios tamaños, a 1500 px). Ella elige las fotos → cada una entra al tablero con el fondo quitado y su link de afiliado tal cual. Si Amazon muestra el control de robots o no hay fotos: "No pudimos leer este link. Agrega la foto desde tu galería" + botón a la galería. Commit c6c254aa (AmazonLinkReader.swift, pruebas AmazonLinkReaderTests). Diseño en Figma pendiente (es prueba; se diseña si funciona). Va junto con la separación de productos en el build 143, que espera OK.
- 9 dic, PO "ok": build 143 en TestFlight (VALID 15:55 hora NY, run 48398798685): Shop Board con link de Amazon (prueba) + separación de productos uno por uno.
- 10 dic, PO "hagamos una analítica de todo": análisis de toda la app (inventario, costos, nube, riesgos, pendientes) en Claude Docs: https://claude.ai/artifact/PvHGbvNSQc6Bbo7J4J1hQL . Hallazgo: el servicio viejo `editdna-web` sigue activo en Render (Starter) sin cambios desde el 8 ago; apagarlo espera OK.
- 10 dic, PO (editor): (1) en la fila de Audio (Speed, Volume…), tocar otro corte ya no cambia la fila a Edit (commit d082a646). (2) Speed y Volume tienen botones "This part / Whole video" (Esta parte / Todo el video); sin nada seleccionado empiezan en Todo el video; "Esta parte" selecciona el corte bajo el cursor. Figma aprobado: 28b Speed v2 (3230:648) y 27b Volume v2 (3230:708); los viejos 3017:1148 y 3017:1089 marcados "YA NO SE USA". Commit 2bd79022.
- 10 dic, PO: green screen en el editor se ponía lento y el audio repetía palabras al reproducir. Causa: la vista previa recortaba cada cuadro con Vision .balanced a tamaño completo y no alcanzaba 30 cuadros/s. Arreglo (commit 8407857a): Vision mira una copia de 640 px, modo .fast en la vista previa y vista previa a máximo 1280 px; el export sigue igual (.accurate, tamaño completo). También: Overlay ya no tiene el botón viejo "Background" (commit 2417f181). Pruebas: dos pruebas de clones lentas fallaron una vez cada una (CloneRenderEndToEnd 207 s > 180; CloneColor "stalled") y pasaron en la otra vuelta. Build 144 enviado a TestFlight con OK de la PO.
- 10 dic: build 144 VALID en TestFlight (3:31 pm NY, run 48633102511; el primer intento no consiguió máquina Mac y se repitió).
- 10 dic, PO: Split no editable → nueva idea "Duplícate con Selly" (copias recortadas en el mismo cuarto, armado por Selly en Match, editable por copia en el editor). Diseño en Figma 3234:121 y 3234:219, espera OK. Split v3 (3233:2, 3233:84) marcado YA NO SE USA. Ver docs/design-audit/duplicate-me/cambios.md.
- 10 dic: Duplícate con Selly construido: iOS 1c9d87f4 + 0df7a19a (pruebas en CI), servidor feat/match-v1 4a2caec4 (8 pruebas nuevas + 499 relacionadas pasan; NO desplegado, espera OK). Ver docs/design-audit/duplicate-me/cambios.md.
- 10 dic: CI iOS de Duplícate (0df7a19a): compila; 194 de 195 pruebas pasan, incluidas las 3 nuevas de copias. Falló solo la prueba lenta de clones (CloneRenderEndToEnd: 195 s, el límite es 180), que falla seguido por la máquina lenta.
- 11 dic, PO "ok": servidor en vivo con Duplícate + green screen sin minutos (Render 4a2caec4 dep-dcdrl4d9fdbs73alv1k0, Modal run 48749197817) y build 145 en TestFlight (run 48749306511). Falta la prueba real con un video de la PO (~1 ¢ Claude + centavos Modal, aprobada).
- 11 dic, PO "ok": Duplícate generalizado (diálogo o juntas/antes-después; la toma principal es el cuarto). Servidor 1648f2e0 (NO desplegado), iOS en CI.
- 11 dic, PO "ok": Duplícate general en vivo (Render 1648f2e0 dep-dce5uhou01pc73e8ge2g, Modal run 48870846126) y build 146 en TestFlight (run 48881583442). CI iOS: intento 1 se cortó a los 30 min (ShopWearItVideo trabada), intento 2 solo CloneColor "stalled" (conocida); las de copias pasaron.
- 11 dic, PO "ok": arreglo Duplícate "juntas" (la toma principal con poca voz se queda completa; Clean Cut solo oye voz) en vivo: servidor 14cdd613 (Render dep-dce83tl9fdbs73e5uu30 + Modal run 48894901887). En Match el video pasa por Clean Cut (~2–3 ¢/min) y luego Duplícate (~1–2 ¢).
- 11 dic, PO: Match con varios videos (el que habla + B-roll; Selly los separa por voz y el motor de B-roll ya desplegado los pone sobre la frase que corresponde). Diseño Figma 3236:121 (página Diseño nuevo 2 dic), espera OK. Corrección: el motor de B-roll (broll_overlay.py, 623cfd8f) SÍ está desplegado desde noviembre; la nota vieja que decía lo contrario quedó superada.
- 12 dic, PO: propuesta de 6 pantallas nuevas para Selly (búsqueda, notificación, mensaje, producto, lista, reseña), llenas solo con lo que ella dice. Figma 3244:121 (página Diseño nuevo 2 dic), espera OK. Las sugerencias al tocar para escribir en Match: Figma 3241:121 (sin "Make an ad"), espera OK; botones grandes 3239:121 YA NO SE USA.
- 12 dic, PO "si" (pantallas + regla de precio TikTok): Figma v2 3246:121 APROBADO (3244:121 YA NO SE USA). Servidor (feat/match-v1 d6b336dc, NO desplegado, espera OK): 6 pantallas nuevas (búsqueda, notificación, mensaje, producto con su foto, lista, reseña) y regla: ningún precio salvo el que ella dice en el video, siempre con «el precio puede variar»; la llamada a comprar ya no usa el precio escrito. Ver docs/design-audit/selly-screens/cambios.md.
- 12 dic, PO "ok": pantallas de Selly + regla de precio TikTok en vivo: servidor d6b336dc (Render dep-dces69s0916s7390s1ug live + Modal run 49031332559 success). La regla también aplica a lo escrito a mano en el editor de gráficas (pregunta abierta a la PO si lo escrito a mano debe poder salir con «el precio puede variar»).
- 12 dic, PO "ok": pantallas como Figma también en el video (su video baja a 393/693 mientras sale la pantalla o el precio; precio = tarjeta 7) en vivo: servidor b03d2a8a (Render dep-dcetug56e07s73are9lg live + Modal run 49042916887 success). Falta probar con un video real.
- 12 dic, PO "ambos": Match con videos hablando + B-roll (tarjetas con etiqueta, Figma 3236:121) y sugerencias al escribir (Figma 3241:121), ambos APROBADO en Figma. iOS 6aaed854 (sin cambios de servidor: el corte ya une varias fuentes y el motor de B-roll las pone). CI corriendo. Ver docs/design-audit/match-multi-video/cambios.md.
- 12 dic: CI iPhone verde (run 49048840050) con Match varios videos + sugerencias (66d52c88). Un error mío (texto 'Photo' repetido en español, cerraba la app en español) lo atrapó la CI y quedó arreglado. Espera OK para el build 147.
- 12 dic, PO "si": build 147 VALID en TestFlight (run 49056486105): Match con videos hablando + B-roll y sugerencias al escribir.
- 13 dic: propuesta «Board con Selly» en Figma (3252:121 A sugerencia, 3252:210 B post + productos con etiqueta Ejemplo/Producto, 3252:323 C Selly lo arma ~2¢, 3252:359 D listo en el chat con Edit board / Share; guardado en Shop board). ESPERA OK. Fase 2 (cambios del board por chat) no incluida.
- 13 dic: ACCESO (anotado por pedido de la PO): las llaves de OpenAI (OPENAI_API_KEY) y kie.ai (KIE_API_KEY) están en el secreto de Modal `cutsell-worker`; se usan desde Modal sin leerlas. Prueba de imágenes (rama exp/image-gen de EditDNA-worker, resultados cifrados): kie Seedream 5.5 1K 9:16 = 4 escenas OK, 14.4 créditos (~7 ¢, ~1.8 ¢ c/u, 17-30 s c/u). OpenAI: el proyecto de la llave no tiene ningún modelo de imagen (403 model_not_found; /v1/models sin 'image') → la PO tiene que habilitar GPT Image 2 en ese proyecto.
- 13 dic: la PO habilitó imágenes en el proyecto de OpenAI. GPT Image 2 calidad baja 1024x1536: 4/4 OK, ~10 s c/u, 158 tokens de imagen de salida c/u (~0.47 ¢ a $30/1M) + ~50 tokens de texto. Comparación con kie Seedream 5.5 (~1.8 ¢, 17-30 s) enviada a la PO. Falta: prueba con fotos reales de producto (montaje y referencia).
- 13 dic, ejercicio PO (producto Walmart + post de referencia, «recrea esto con mi producto»): GPT Image 2 edits con 2 fotos: baja ~2.1 ¢ (1922 tokens de imagen de entrada $8/1M + 158 de salida), ~13 s; media ~5.7 ¢, ~27 s. kie Seedream 5.5 image-to-image 1.5K: ~3.2 ¢ c/u (12.96 créditos por 2), 18-25 s. Los 5 quitaron texto, precio, logo y avatar del post. Entradas viajaron cifradas (llave privada solo en Modal Dict); resultados cifrados.
- 13 dic, ejercicio 2 (PO: la referencia es la IDEA, crear otro lugar, no copiar): Selly (Claude Sonnet, 2818+891 tokens) lee producto + referencia, escribe la idea y 3 escenas NUEVAS; GPT Image 2 baja recibe SOLO la foto del producto (nunca la referencia): entrada de ladrillo, pasillo interior, balcón al atardecer. ~1.3 ¢ por imagen + Selly. Run 49125705715. Limpieza de la rama de resultados pendiente con el siguiente push (CLEANUP).
- 13 dic, PO: antes de crear, si el pedido no dice dónde va el producto, Selly pregunta (simple). Figma 3253:121 (B2, entre B y C; C y D movidos a la derecha): «Where should your topiary go?» + 4 lugares que le quedan a SU producto (los propone Selly al leer la foto) + «Like the reference» + «You choose»; o escribirlo. Si el pedido ya dice el lugar, no pregunta. ESPERA OK. Por defecto: idea nueva (la referencia no va al generador); «Like the reference» = usarla como fondo.
- 13 dic, PO: menú nuevo tipo ChatGPT. Figma Nav v2 (ESPERA OK): 3256:121 Home (inicio de siempre + botón Perfil arriba a la derecha), 3256:282 Selly (chat, antes Match; caja sobre la barra), 3256:316 Todo (10 tarjetas: Clean Cut, Edits, B-roll, Batch and Plan, Clone, Green screen, Sales Mix, Shop board, My kit, Voiceover SOON; ⚙ = Perfil), 3256:388 ícono de Selly (carrito con ojitos, normal/elegido). Barra flotante blanca de 3 sin texto. Nada se quita.
- 13 dic, PO: Nav v2 con los íconos de shopping (Iconos de productos) en las 3 pantallas (en Todo, azul suave por el fondo claro) y saludo como ChatGPT: centrado, 2 líneas que cambian (línea 1: hora/día/nombre, p. ej. «Morning, Swanny ✌️» / «Happy Sunday 🌱»; línea 2: pregunta, p. ej. «What are we selling today?»). En Selly reemplaza «Hi, I'm Selly / What's on your mind?»; en Home reemplaza «Early bird, Swanny». ESPERA OK.
- 13 dic, PO «sí, me encanta»: saludos aprobados (Figma 3258:2) y Nav v2 APROBADO. Programado (iOS b8d816c6): barra de 3 (Home · Selly · Todo, sin texto, íconos dibujados: casa, carrito con ojitos, 4 círculos), AllToolsView (10 tarjetas: cada una abre lo mismo que antes; ⚙ = Perfil), botón Perfil en Home, saludo de 2 líneas (SellyGreeting: fecha de ventas > día > hora, nombre ~50 %, no repite, ES), Selly sin botón atrás y con la barra. Figma: la tarjeta «Clone» pasó a «Split screen · NEW» (nombre actual de la app, PO 7 dic). CI corriendo.
- 13 dic: CI iPhone verde con Nav v2 (run 49129374000, 205 pruebas, 4 nuevas de NavV2Tests). Espera OK para TestFlight.
- 13 dic, PO: «el mismo azul en las pantallas». Figma: Selly (3256:282) ahora con el degradado de Home (0B23A8→1B46FA→2E7AFF→D1E5FF + brillos); en la app Selly ya usaba ese fondo (HomeV2Backdrop desde el 7 dic). Nueva propuesta Todo AZUL (3260:7, ESPERA OK); el build 148 lleva Todo claro.
- 13 dic, PO: «me gusta más este estilo de gradient» (captura ChatGPT dot). Figma Nav v3 (ESPERA OK): 3261:2 Home, 3261:143 Selly, 3261:238 Todo -- #4998F4 arriba (medido en la captura) que se desvanece a blanco ~70 % + brillo azul al centro; texto blanco sobre azul, tinta #0B1020 / gris #5D6170 sobre lo claro; íconos blancos 10 % arriba y azules 16 % abajo; Record/Upload, caja y tarjetas con borde/sombra suave. Las versiones anteriores quedan.
- 13 dic, PO «pero era con mi azul»: Nav v3 (3261:2/143/238) cambiado al azul CutSell #1B46FA arriba, mismo desvanecido a blanco y brillo al centro (no el #4998F4 de ChatGPT). ESPERA OK.
- 13 dic, PO «exactooo»: Nav v3 APROBADO (3261:2/143/238). iOS bbf71a46: HomeV2Backdrop(.fade) por defecto (azul #1B46FA → blanco + brillo; íconos blancos arriba/azules abajo) en Home, Selly (inicio) y Todo; el chat de Selly ya empezado sigue con el azul profundo (.deep) porque sus burbujas son blancas; saludo de Selly en tinta; chip «Editing with», Record/Upload y caja con borde/sombra. CI corriendo; el build 148 lleva el azul de antes.
- 13 dic: build 148 VALID en TestFlight (run 49132242532): Nav v2 (barra Home · Selly · Todo, saludos), con el azul de antes.
- 13 dic: CI iPhone verde con Nav v3 (run 49133619521 intento 3: 206 pruebas, 0 fallas). Intento 1 se cayó en GreenScreenV3Tests (reinicio del simulador) e intento 2 se trabó >1 h; sin fallas de prueba en ninguno. Espera OK para el build 149.
- 13 dic, PO: el saludo debe tener el mismo lugar y letra que ChatGPT. Medido en su captura (1206×2622, ×3.09): centrado en la mitad de la pantalla (línea 1 a 393 pt, línea 2 a 421 pt de 848), las 2 líneas del mismo tamaño (~22 pt, interlínea 28), SF Pro Regular, #0D0D0D y #5D5D5D. Figma Nav v4 (ESPERA OK): 3264:2 Home (video de Selly más bajito arriba 128–368, saludo al centro, Record/Upload a 470), 3264:133 Selly (Selly más chica arriba 200–362, saludo al centro). v3 queda hasta que la PO apruebe v4. Build 149 NO enviado todavía.
- 13 dic, PO: «la letra y espacio de la 2.ª línea no es igual a ChatGPT». Re-medido a ×3 exacto: las 2 líneas del mismo tamaño (SF Pro 20), líneas de base a 29 pt. Figma v4 corregido y comparado lado a lado.
- 13 dic, PO (captura de su app, build 148): Record/Upload abajo como en la app; los colores grises no se leían sobre el azul. Figma Nav v5 (3267:2 Home, 3267:133 Selly): saludo blanco + lila #BFC6EE (los de su app), Record/Upload sobre la barra; en Home la tarjeta «Editing with» escondida (no borrada; en la app solo sale al elegir un modo). v4 (3264:2/133) marcado «YA NO SE USA». PO «sí»: APROBADO.
- 13 dic: iOS 1fe16a6f Nav v5: SellyGreetingView SF Pro 20 Regular en las 2 líneas, tracking −0.45, 29 pt entre líneas base, blanco / #BFC6EE; Home: Selly (máx. 240 pt) y el saludo debajo al centro, Record/Upload abajo como antes; Selly: el mismo video de Home (llega + selfie, 240 pt) y saludo debajo (PO «debe correr el video del menú»; Figma 3268:2). NavV5Tests. CI corriendo. Build 149 (v3 + v5) NO enviado: espera OK.
- 13 dic: CI iPhone verde con Nav v5 + video de Selly igual a Home (run 49174653133, 0a4a4624: 207 pruebas, 0 fallas, 1 saltada). Espera OK para el build 149 (Nav v3 + v5).
- 13 dic: build 149 VALID en TestFlight (run 49177510653, 55847264): Nav v3 (degradado azul CutSell → blanco) + Nav v5 (saludo como ChatGPT, blanco + lila; Selly con el mismo video de Home).
- 14 dic, PO (captura ChatGPT dot): «esta no es la degradación que tiene el app». Medido en su captura y ajustado (error 2 %): un DOMO azul sobre blanco -- centro (50 %, −44 %), radios 0.878 ancho × 0.85 alto, sólido hasta d 0.985 y blanco desde d 1.46 (suave); los lados se aclaran antes que el centro, blanco a ~75 %. El de la app (lineal + brillo) se aclaraba antes al centro y el brillo cortaba en una curva. Figma Nav v6 (3269:2 Home, 3269:134 Selly; v5 «YA NO SE USA»), con el azul #1B46FA. iOS: HomeV2Backdrop(.fade) = blanco + EllipticalGradient (domeStops) en vez de lineal + brillo; DomeBackdropTests. ESPERA OK de la PO.
- 14 dic, PO «sí»: Nav v6 (fondo domo como ChatGPT, azul CutSell) APROBADO. CI corriendo con dd2b5072.
- 14 dic: CI iPhone verde con Nav v6 (run 49283328178 intento 3, dd2b5072: 208 pruebas, 0 fallas). Intento 1: MatchMotorTests green screen se trabó (>1 min); intento 2: CloneRenderEndToEndTests «stalled»; ambos render de video en el simulador, sin relación con el fondo. Espera OK para el build 150.
- 14 dic: build 150 VALID en TestFlight (run 49301652614, 7ab62de6): Nav v6, fondo domo como ChatGPT con el azul CutSell.
- 15 dic, PO: Selly ahora es el CARRITO (mascota de su propuesta; el logo no cambia). Videos de la PO (Higgsfield) 3 → 4 → 2: 3 = cae la etiqueta y se llena (cortado en el cuadro 116, cuando está lleno), 4 = sale corriendo y regresa (sigue justo donde corta el 3), 2 = quieto en bucle; 1, 5 y 6 eliminados por la PO. Sin fondo hechos aquí (fondo azul fuera, la pantalla del carrito rellena, sin brillo, sombra neutra; mismo tamaño y lugar en los 3; misma resolución), como `selly_cart{3,4,2}_alpha2.mp4` (imagen | máscara) + `selly_cart_cut2.png`. FALTA subirlos a R2 (AWS pide iniciar sesión otra vez).
- 15 dic, PO: posiciones como la pantalla «Meet your dot» de ChatGPT: saludo (1.ª línea) al 64.9 % de la pantalla, el carrito con las ruedas al 55.2 %, 62 % de ancho y la carita al centro; Home y Selly alineados. De día el saludo oscuro (#0D0D0D / #5D5D5D); de noche blanco / #BFC6EE. Burbujas de vidrio «Hey <nombre>!» y «What are we selling today?» sobre el carrito (sin los videos del robot por modo). $ fuera del logo (ahora arriba del carrito); camiseta en vez de guitarras.
- 15 dic, PO: modo NOCHE de la puesta a la salida del sol (sin permiso de ubicación: lugar por la zona horaria del iPhone, ecuaciones NOAA). Colores de noche medidos de su captura de ChatGPT (azul marino → violeta gris → negro) sobre el mismo domo; barra, Record/Upload y la caja de Selly oscuros solo en Home, Selly y All tools.
- Figma Nav v7: 3271:2 (Home día), 3271:141 (Home noche), 3271:280 (Selly día), 3271:380 (Selly noche); v6 «YA NO SE USA». El carrito va como cuadro marcado (Figma no deja subir imágenes desde aquí).
- 15 dic: CI iPhone verde con Nav v7 (run 49631820017, 8249741b; la 1.ª corrida no compiló: constantes en tipo genérico, corregido). Build 151 NO enviado: falta subir los videos del carrito a R2 (AWS pide iniciar sesión) y el OK de la PO.
- 15 dic: videos del carrito subidos (selly_cart{2,3,4}_alpha2.mp4 + selly_cart_cut2.png): S3 cutsell/design-assets/2026-12-02/ (PUT firmado, 200) y copiados a R2 assets/design/v1/ con el workflow probe/design-upload (d2b5cc71, run verde: todos los tamaños iguales; nada borrado). El manifiesto del servidor los lista solo (lee la carpeta). Espera OK para el build 151.
- 15 dic: build 151 VALID en TestFlight (run 49643223572, 5a0f347f): Selly carrito 3→4→2 + burbujas, posiciones como «Meet your dot», saludo oscuro de día, noche del atardecer al amanecer, $ movido, camiseta.
- 16 dic, PO: 4 videos terminados por ella (fondo incluido; cada uno día | noche lado a lado, 1080×1170, cada mitad 540×1170): Home los pasa a pantalla completa en este orden: «pinta la pantalla» → «etiqueta» → «historia de compras» → «flotando» (se repite). De día la mitad izquierda, de noche la derecha (SunClock). Nombres en R2: home_show_1_paint / 2_tag / 3_shopping / 4_float .mp4. iOS: `HomeShow`, `HomeShowVideo` (cola sin cortes, recorte con composición). Saludo y burbujas encima; con un modo elegido, como antes. Pendiente: subirlos (AWS pide iniciar sesión otra vez). Aviso a la PO: cada mitad es 540×1170, en el iPhone se verá algo suave.
- 16 dic: 4 videos de Home subidos (S3 PUT 200 → R2 con probe/design-upload 050b11fa, run verde, nada borrado): home_show_1_paint (pinta la pantalla), 2_tag (etiqueta), 3_shopping (historia de compras), 4_float (flotando).
- 16 dic: build 152 (44e4ff8b) subido a App Store Connect (run 49860796197 intento 2; el intento 1 se canceló sin Mac asignada). Apple aún lo procesaba al terminar el run. CI iPhone: 3.ª corrida verde (las 2 primeras se trabaron en el simulador: green screen / sin registro).
- 16 dic, PO (capturas del build 152): «el robot sigue saliendo», «el menú sigue el anterior», «Editing with» tapaba el saludo; y quiere Record/Upload dentro de un + como ChatGPT. Figma Nav v8: 3272:2/144 (Home día, + cerrado/abierto), 3272:301/443 (noche); el menú del + dice **Camera** y **Photos** (PO). All tools como el menú de ChatGPT: 3274:2 (día) / 3274:90 (noche): tarjetas simples (nombre SF Pro 17 + icono de color 26 pt), ⚙ arriba, búsqueda abajo; iconos de B-roll, Batch and Plan, Sales Mix y Shop board rehechos «con sentido» (PO «exacto»). Sin generar imágenes en Higgsfield (0 créditos).
- 16 dic: iOS: `AllToolsView` nuevo (ToolCard / ToolPalette, búsqueda), `CreateWithMenu` con las mismas tarjetas (sin robot), Home: `+` con `PlusMenu` (Camera = hubRecord, Photos = hubMode_single), el chip «Editing with» junto al +, y los videos de la PO también con un modo elegido (ya no sale el robot en Home). Iconos SVG en Assets/Tools. NavV8Tests.
- 16 dic: CI iPhone verde con Nav v8 (run 49890308994 intento 2, a0ba914f: 219 pruebas, 0 fallas, 1 saltada; el intento 1 se trabó en la prueba de green screen del simulador, como antes).
- 16 dic, PO: «los videos se ven blurry». Causa: cada mitad de sus videos de Home mide 540×1170 y va muy comprimida (0.4–1.8 Mbps para las 2 mitades). Por pedido de la PO («generalos tú») se mejoraron en Higgsfield (ByteDance upscale, preset aigc, 1080p, 24 fps), día y noche por separado: 8 videos, 18.5 créditos (5275.54 → 5257.02). Para eso las mitades se subieron a S3 cutsell/design-assets/upscale-src/ y se importaron a Higgsfield con un enlace temporal. Resultados en la biblioteca de Higgsfield de la PO; desde aquí no se pueden bajar (el host de descargas está bloqueado) y el ayudante de copia por Modal (rama exp/asset-fetch) fue bloqueado por el control de seguridad: espera que la PO los adjunte o lo autorice. Build 153 NO enviado.
- 16 dic: la PO adjuntó los 8 videos mejorados (1080×2340, uno de día y uno de noche por video). Sus correcciones: «el $ se queda azul», «el hilo blanco no se ve», «Selly no está alineado», y un «corte / línea descuadrada en el marco derecho» de la intro. Arreglado aquí, sin Higgsfield (0 créditos), con su mismo fondo:
  - **Selly centrado:** medido por los ojos y la sonrisa, los 4 videos terminan con la carita a x 616 de 1080 (76 px a la derecha). Se separa el carrito de su fondo (la placa = cuadro 0 de «etiqueta») y se mueve −76 px en los 8 videos. Ahora la carita queda en x 538–542 y no salta entre videos. En «pinta la pantalla» se mueve después de que termina la pintura (cuadros 100–112).
  - **$ blanco:** el trazo del $ azul (≥600 px, dentro de la etiqueta) pasa a blanco suave. El hoyo de la etiqueta y el borde no se tocan.
  - **Hilo:** se juntan los pedacitos del hilo y se dibuja una curva continua de 3 px blanca hasta la argolla.
  - **Borde derecho de la intro:** la pintura se cortaba en x 1045 (franja de fondo + línea). Se rellena con el color de la pintura en esa fila, cuadros 30–110.
  - Scripts: scratchpad fix/refit2.py + fix/edgefix.py (no están en el repo).
- 16 dic: iOS 51822d90 Home show v2. `HomeShow.files(night:)` = home_show_{1_paint,2_tag,3_shopping,4_float}_{day,night}.mp4 a pantalla completa, sin recorte. Al atardecer o amanecer pasa directo al bucle de la otra versión. Mientras no estén en R2 sigue el set lado a lado. HomeShowTests.testDayNightFiles.
- 16 dic, PO: «horrible, tienen transparencias» (la selfie, la pintura). Causa: para mover a Selly se des-mezclaba del fondo, y en las partes oscuras del carrito se asomaban los iconos. Arreglo (v7): el carrito y todo lo que carga va como una pieza SÓLIDA (lo que difiere del fondo, con huecos rellenos y borde suave de 2 px), movida con sus propios píxeles, sin des-mezclar. Revisado de cerca en la selfie, la pintura y la noche: sin transparencias. CI iPhone verde con 51822d90 (Home show v2), run 49935872426.
- 16 dic, PO: probar Kling 3.0 Omni Edit para centrar a Selly («etiqueta» de día, 10 créditos). Resultado: NO movió a Selly (la carita quedó en x 615 igual que el original) y bajó la resolución a 976×2120. No se hicieron los otros 7.
- 16 dic, PO: crear clips NUEVOS separados en Higgsfield con Seedance 2.5, solo de día, 5 s a 1080p, 80 créditos c/u (400 en total):
  - Los clips: pintura (A completo), llegada (B 1.5–3 s), ticket colgando (B 3–4.9 s), carrito con la compra corriendo (C 3–9 s) y flotando (D). La PO lo confirmó con el mapa por segundos. Se quitan los lentes, la selfie y las bolsas.
  - Método: omni_reference. Cuadro de inicio y de final ya centrados, sobre su fondo (sacados de las versiones arregladas), y su video original como guía del movimiento.
  - Subida: S3 cutsell/design-assets/seedance-src/ (Content-Type firmado) → media_import_url.
  - Jobs: pintura 8dc094a7, llegada da080942, ticket 36ba67ec, corriendo 17c4a269, flotando 3ba0d21e.
  - Desde aquí no se pueden bajar (CDN de Higgsfield bloqueado): la PO los adjunta para medir el centro.
- 16 dic: versión gratis de los 8 videos con QA cuadro por cuadro contra su original (fix/qa.py), entregada parcial: pinta v9, etiqueta v11, flotando v8. Arreglado: carrito sólido (no se trasluce), sin hilo falso sobre objetos, hilo que sigue su propio trazo, sin manchas blancas en los lentes.
- 17 dic, PO: «esto es lo que va en home». Home v3, en este orden:
  1. home3_1_tag: su etiqueta mejorada, 5 s.
  2. home3_2_shopping: su historia de compras, a la que se le quitó la parte de los lentes con la selfie (del segundo 8.0 al 16.0). Lleva un fundido de 0.25 s y dura 15.9 s.
  3. home3_3_dot: el estilo Dot, de Seedance 22eb1fc4, reescalado de 978×2120 a 1080×2340. Es el que se repite.
  - Subidos a R2 (assets/design/v1/) con el run 50102304591; los bytes coinciden en los 3 y no se borró nada.
  - App 4459382a: HomeShow.v3Files tiene prioridad sobre v2 y v1. De noche se usan los mismos videos hasta que existan los archivos *_night. Las burbujas esperan a que terminen tag y shopping.
  - Aviso: al pasar de shopping a dot, Selly salta unos 42 px a la derecha. En shopping la carita queda en x 615 y en dot en x 657, porque dot va centrado con la opción C (el carrito completo). El fondo de dot también fue redibujado por la IA.
  - Créditos de hoy (Seedance): 160 al lado (no sirvió), 160 Dot con la carita centrada (A), 160 Dot centrado C, 160 carrera con selfie y 320 versiones verdes (estas no se usaron). La PO aprobó cada gasto.
- 17 dic, PO: «siguen saliendo cosas del menú anterior, el robot». Explicación: ella tiene el build 152; Nav v8 (a0ba914f) nunca se mandó. Además, 442f5bd9 quita el robot que todavía podía salir en tres lugares; en los tres va el carrito o su foto fija:
  - Home, cuando se elige un modo (antes mostraba el video del robot de ese modo).
  - La pestaña Selly, mientras no han cargado los videos del carrito.
  - La pantalla de progreso de Sales Mix.
- CI verde en 442f5bd9: run 50104678173, intento 2, 221 pruebas, 0 fallas. El intento 1 se colgó en las pruebas de video y no tuvo ninguna aserción fallida. El build 153 espera el OK de la PO.
- 17 dic: build 153 subido a TestFlight (run 50117998847, commit 607ec724) con el OK de la PO.
- 17 dic, PO: «bordes MORDIDOS» en el video Dot y en la pestaña Selly. Causa: los recortes míos. En el cuadro centrado C quedó un halo con pedazos del fondo viejo, y Seedance lo copió; además Seedance devolvió 978×2120. Los videos de la pestaña Selly (selly_cart*_alpha2) eran recortes del 15 dic. Arreglo: la pestaña Selly ahora usa el mismo video Dot de Home a pantalla completa, con su fondo, sin recortes. El video Dot se puede regenerar desde un cuadro limpio (selly_C_clean.png, con el borde separado de su fondo), pero falta el OK de créditos.
- 17 dic: Dot en 4K (Seedance 16121d48, 224 créditos), generado desde el cuadro limpio. Revisado: sin halo en la etiqueta ni en el mango. Empieza y termina centrado (x 540.5) y gira ±25 px, como se pidió. Se pasó de 1956×4240 a 1080×2340 y quedó como home3_3_dot4k.mp4; lo usan Home y la pestaña Selly. El anterior (home3_3_dot) se queda en R2.
- 17–18 dic: rediseño de Home en Figma (archivo rXfUuJQgwZIZJTuONvU1Z7, página «📱 Diseño nuevo · 2 dic»): frames «Nav v8 · Home A…O», «Camino simple 1–4», «Nuevo desde cero 1–3», «Home PRO» (con y sin íconos, sin panel). Solo propuestas; nada en el app. Decisiones de la PO: Selly AI (clean cut) + Editor en Home; «Selly AI PRO» = pestaña del carrito, plan aparte por costos; barra actual + botón de cámara. Pendiente: barra 1 o 2, nombres finales, si la meta/niveles entran.
- 19 dic: Selly AI PRO revisado: activo en cutsell-api (feat/simple-engine-v1, b03d2a8, 12 dic), catálogo fijo de ~40 acciones (advanced_edit.py), modelo Claude Sonnet 5.5; sin candado de plan hoy. Guía de Notion (HyperFrames + reanimate) leída y comparada; propuesta de prueba (< 5 USD) pendiente de OK.
- 19 dic, PO: mascota nueva (robot blanco con etiqueta $ y carrito), 10 videos de Higgsfield en verde. Recortados una vez (sin verde, bordes revisados), todos en el mismo lugar y tamaño sobre fondo azul→blanco sin íconos, con sombra suave; 1080×2340 H.264. En R2 assets/design/v1/mascot_v1_01..10 (copiados byte a byte, run de probe/design-upload). Nada de video en el repo.
- 19 dic: app (8c3a6ef8, b22ae89d, dde3d6c8): MascotDirector decide el clip: primera vez → entra con el carrito; vuelve en < 10 min → saluda; vuelve después de un rato (día o noche) → está acostada y se levanta (2 versiones, una por día); después de 1 día o más (de día) → entra otra vez. En espera parpadea; cada 25 s un movimiento pequeño. Toque → salta / se mete al carrito / selfie, sin repetir, con vibración; no corta una animación a la mitad. Video listo → mira el teléfono y se alegra; exportó → salta. Pestaña Selly: su loop. Sin los 10 videos en el iPhone sigue el Home anterior. CI verde (run 50544157185, 228 pruebas, 0 fallas). No probado en iPhone real todavía; build pendiente del OK de la PO.
- 19 dic, PO: «agrega las 3 (Cover, Extraer audio, Adjust) y que funcionen… arregla que todo funcione así (CutAI)» con 2 grabaciones de CutAI. Figma: «Editor v6.1» A–F (3308:123/224/325/414/513/600); los 2 primeros v6 quedan «YA NO SE USA». App (faf2f182): ‹ y nombre a la izquierda del video, Export + 1080p a la derecha, video 409 pt; barra blanca con íconos planos; al tocar video/audio/foto la barra cambia a sus herramientas con ‹ y Delete fijo en rojo; la línea de reproducción queda fija en el centro y las pistas se deslizan (cambia la decisión del 21 nov, línea que se mueve); «Video sound» y Cover a la izquierda del video, antes del 0:00. Adjust (Brightness, Contrast, Saturation, Warmth, Vignette → draft color_adjust, que ya leían el preview, la exportación y el servidor). Extract: el sonido del video (con sus cortes y velocidad) pasa a la fila de sonidos y el video queda en 0 %. Cover: cuadro del video o foto, guardado en el iPhone por corte, es el primer cuadro del video exportado. Crop/Resize aún no. Sin build hasta el OK.
- 19 dic: build 156 subido a TestFlight (run 50570149067, commit 5beafee6) con el OK de la PO: mascota v1 + editor v6.1 (Cover, Extract, Adjust, barras por selección, línea fija al centro). Pendiente: prueba en iPhone real.
- 20 dic, PO (capturas build 156): barra y botones desajustados, falta Delete, falta Captions en el menú del video. App (v6.2): barra en el orden de CutAI (Split · Audio · Extract · Text · Overlay · Captions · Duplicate · Delete · Green screen · Adjust · Style · Edit), íconos finos, 53 pt; controles en los lugares de CutAI; Captions al tocar el video; pistas blancas, tiempo 17 pt con la regla en la misma línea; Cover muestra el primer cuadro. Delete sin nada tocado borra el clip bajo la línea. Figma 3309:123 (A v6.2); 3308:123 «YA NO SE USA». CI verde (run 50589704139).
- 20 dic, PO: nombre «Green screen» se cortaba → cada botón toma el ancho de su nombre completo. PO: la línea de video no seguía sola al soltar el dedo → un deslizón rápido sigue moviendo las pistas y frena poco a poco (~0,7 s), como CutAI; otro toque lo para. CI verde (run 50593011552).
- 20 dic: build 157 en TestFlight (run 50595921662, commit 388d0467, VALID) con el OK de la PO: editor v6.2 + nombres completos + deslizón. Ícono nuevo (bolsa + play + cinta) en bocetos /home/claude/icon, sin decidir; no va en este build. No copiar exacto el ícono de Apple (regla 5.2.5).
- 20 dic, PO (build 157): «cambiaste mis iconos… no era copiar los de ellos»; barra muy grande y sin orillas. Vuelven los íconos de CutSell (Ed4/Ed5 y los SF de antes), íconos 18 pt, nombres 10,5 pt, 48 pt por herramienta, 12 pt de orilla a cada lado. CI verde (run 50597938133).
- 20 dic: build 158 en TestFlight (run 50603524900, commit bfd16be7, VALID) con el OK de la PO: íconos propios de vuelta, barra más chica con orillas.
- 20 dic, PO: flash/brinco al tocar la mascota → MascotStage con 2 capas (bucle sin cortes con AVPlayerLooper + capa de un solo clip que aparece solo con su primer cuadro listo); destello de cámara en la selfie → arreglado en mascot_v1_06b_selfie.mp4 (cuadros 102–105 mezclados), falta subirlo a R2 (AWS pide iniciar sesión); el app sigue con 06_selfie hasta subirlo. PO: barra del editor muy abajo y sin borde → medida en capturas de CutAI: barra de 97 pt (8 + 50 + indicador + 5), íconos al mismo tamaño visible (~20 pt; los Ed4/Ed5 a 34 pt por su margen). CI verde (run 50682555717).
- 20 dic: selfie sin destello subida (S3 → R2 run 50693343107, mascot_v1_06b_selfie.mp4 919731 bytes OK, nada borrado); app usa 06b. Build 159 en TestFlight (run 50695244319, commit fb467dd8, VALID) con el OK de la PO: barra del editor a la medida de CutAI, mascota sin flash.
- 20 dic, PO: «todos los videos deben estar en constante rotación… en Selly y en Home». MascotDirector.rotation (los 9 movimientos, sin repetir seguido) con 1,5 s de pausa; un toque corta un clip de la rotación; entrar/acostada aparecen con fundido 0,3 s; la pestaña Selly usa el mismo MascotStage (sin toques). CI verde (run 50706378847, tras un fallo conocido del simulador en AutoPauseTests).
- 21 dic: build 160 en TestFlight (run 50811206347, 2º intento; el 1º se canceló esperando máquina macOS) con el OK de la PO: mascota en rotación constante en Home y Selly.
- 21 dic, PO: «el primer video debe ser ese… cuando aparece escondiéndose» → cada vez que se abre el app empieza con la entrada (03_enter), luego la rotación. Al volver del fondo sigue la regla de antes (saluda / acostada / entra). CI verde (run 50826829371, tras el fallo conocido de AutoPauseTests).
- 21 dic, PO: green screen «graba lento, atrabajada, sale de lado» → dibujo fuera de la cola de la cámara, una sola petición Vision reutilizada, siempre derecho (commit 9b5724d4, CI 50910729865 OK).
- 21 dic, PO: B-roll «no termina, da error» (5:05 pm, 4 clips) → el servidor no oyó ninguna palabra en el clip HABLANDO (NoSpeechError, 5 intentos); los B-roll sin audio están bien (nunca se escuchan). Causa del clip sin voz: sin confirmar.
- 21 dic, PO: «no está adjuntando el b-roll» (Combine, video hablando de 0:10) → el corte terminó OK pero 0 B-roll: 3 s de cara al inicio + 3 s al final no dejaban 2 s libres. Con su OK: en videos < 15 s esas zonas bajan a 15 % (mín. 1 s), una pieza puede empezar en cualquier palabra y el cierre nunca quita el espacio de una pieza; ≥ 15 s igual. feat/simple-engine-v1, worker Modal desplegado (run 50922844334 OK). Sin costo nuevo.
- 21 dic, PO (2 grabaciones): pantalla negra en la cámara tras «Add 1 shot» y al «Continue» → «Ready to edit» se abre desde onDismiss de la galería (sin el temporizador de 0,45 s que a veces lo perdía), igual al volver a la galería; la cámara se prende debajo de «Choose your style». CI 50917848400 OK. Build pedido a TestFlight con su OK (run 50922936391).
- 21 dic, PO: «no sube automático la pantalla Ready to edit» (B-roll desde la galería de la cámara) → «Ready to edit» sale dentro de la misma pantalla de la galería. CI 50929512162 OK.
- 22 dic, PO (grabación 11:34): «nada del menú funciona» en el editor → los toques llegan (Split / Duplicate actúan, el clip se marca) pero todo lo que entra con animación (filas del menú, paneles, avisos) no aparece. Arreglo: una sola fila de botones y editor sin animaciones (33a75a27, CI 51116323516 OK; sin probar en un iPhone). Causa de las animaciones trabadas: ABIERTA. Build 162 pedido con su OK.
- 22 dic, PO (build 162): Sound off, Green screen, Adjust, Style y Edit siguen sin reaccionar → quitar las animaciones NO era la causa. En el simulador (iOS 26.2, corte de ejemplo) los toques en Adjust, Edit, Captions y sonido sí funcionan (run 51143524581); falta probar en iOS 27. ABIERTO.
- 22 dic, PO: Extract repetido creaba copias («Music 5», «Music 6») → solo se extrae si el video tiene sonido; sin barras de sonido en un clip callado. CI 51151473139 OK, sin build.
- 22 dic, PO: «rediseñar el app, recortar las pantallas» → propuesta «App simple v1», 8 pantallas, Figma 3320:213 (docs/design-audit/app-simple-v1). Espera OK.
- 22 dic, PO: New video = hoja B y Home = opción 3 aprobadas (docs/design-audit/app-simple-v1). Sin construir todavía.
- 22 dic, PO: en la Home 3 el PRIMER video de Selly es el de esconderse a un lado y otro (03_enter); después saluda. La sombra va aparte y sigue a Selly; al asomarse, el cuerpo queda detrás del panel blanco.
- 22 dic, PO: orden de la entrada de Selly: NO empieza caminando en el centro. Se asoma derecha → izquierda, 2 veces, y luego entra con el carrito y saluda (cuadros a 15 fps de 03_enter: 37–107, 37–107, 120–180). Reemplaza el orden anterior.
- 22 dic: 53 pantallas nuevas enviadas a la PO (docs/design-audit/app-simple-v1), esperan OK. Home v3 construida en código (sin build): en el simulador la Home sale bien; la hoja New video salía corrida → arreglada, falta volver a verla. AWS pide iniciar sesión: el video mascot_v2_01_hide sigue sin subir. Botones del editor: ABIERTO; las dos grabaciones son del mismo video con muchos cambios; prueba con un caso parecido en cola.
- 22 dic: esquema revisado y reducido de 53 a 16 pantallas (docs/design-audit/app-simple-v1), espera OK de la PO. Home v3 en código: pruebas del app en verde (run 51209406135). Editor: prueba en cola por falta de máquinas macOS.
- 22 dic (noche), PO: «una loquera de funciones que estás inventando, ¿ese es el mapa para el app?» → el esquema de 16 pantallas queda DESCARTADO como mapa (grabar varios clips con bandeja y «Fill my week» con cortes nuevos eran inventos; Green screen, cámara, Split y Shop board mal dibujados). PO «sí»: mapa con pantallas REALES del build 162 (33a75a27), 67 capturas del simulador (run 51218957726, rama ios-shots/result-macos-15) + cuadros de sus grabaciones (solo por chat, no en el repo). Hallazgos del build 162: Clean Cut, B-roll y Split abren el mismo Home con otra etiqueta; B-roll abre la misma cámara con «+ B-roll» apagado; Plan no tiene botón directo en la barra ni en All tools; Voiceover solo dice «Coming soon»; My kit está en dos lugares. Siguiente: la PO marca qué se queda, se une o se quita; no diseñar ni programar pantallas nuevas antes. Pendiente su OK para mover en Figma lo no aprobado a una página «Descartado».
- 22 dic (10:50 pm), flujo corto. PO: «Before you record» se quita DEFINITIVAMENTE; «Your cut is ready» no hace falta (directo al editor); la propuesta «Ready to edit» (producto + estilo juntos) le parece MUCHO MEJOR que la captura de referencia que mandó; el corte debe empezar en esa misma pantalla, sin moverse a otra; subir fotos con la pantalla más pequeña. Dibujado (solo por chat, PROPUESTA, espera OK): New video → Cámara o galería a media pantalla → Ready to edit = Processing (misma pantalla) → Editor solo. Notas de código: Green screen ya abre el editor solo (ProcessingScreen.onChange); EditorPrewarm hoy corre en ReadyContent; Overlap audio solo se escoge antes del corte. Sin responder: Tools con 4 botones, dónde subir varios videos separados (sugerido: Plan), limpieza de Figma. No programado.
- 22 dic (11 pm), «Ready to edit» (PROPUESTA v4, solo por chat, espera OK). PO: el B-roll puede tener más de 10 shots (tira deslizable con + primero + hoja con todos en cuadrícula para ordenar, × y bocina); ícono del producto de más; íconos 3D «muy funky», quiere algo más profesional (línea fina, un color); «no quiero el color del app en fondo, se ve muy cargado cada pantalla» → fondo claro, azul solo en botón y switches. Regla para las pantallas que siguen (el Home aprobado no se tocó).
- 23 dic, «Ready to edit» como pantalla aparte NO le gustó a la PO (varias versiones). Propuesta actual (solo por chat, espera OK): la MISMA cámara después de STOP. Nombre del producto arriba (se toca para cambiarlo); PO: «los botones de overlap audio y auto zoom en la parte negra, así como Retake y Create video»; B-roll en tira sobre el video con + primero y Keep this order; el corte corre ahí mismo y se abre el editor solo. NUEVO: Retake (Change si viene de Photos), producto arriba en la cámara, hoja con todos los shots. No programado.
- 23 dic (5:24 pm), PO: seguir con la galería que YA existe (B-roll se marca en el mismo video y se numera en el orden en que se toca), no dos pasos; no le gustan las galerías a media pantalla; la vista negra después de STOP «no va con lo que estamos haciendo, sin branding»; el Processing tampoco le gustó. Propuesta v3 (solo por chat, espera OK): UNA galería a pantalla completa para uno, varios o B-roll, sin Single/Bulk/Combine; «Your video» claro con los clips en secuencia numerada (Talking / B-roll) + Product, Overlap audio, Auto Zoom y Create video; el corte en claro con Selly; editor se abre solo. No programado.
- 23 dic (5:40 pm), PO: en el flujo faltaba la pregunta de marca y producto. Flujo v4 (solo por chat, espera OK): «What are you promoting?» (la hoja que ya existe, sin cambios) sube sola sobre «Your video» después de Continue / STOP / Done; el producto queda puesto en la fila Product y se cambia ahí. Se quita el nombre del producto arriba en la cámara (propuesta anterior). El corte lleva a Selly en VIDEO (idle en bucle + ready al 100%), hace falta versión con fondo blanco; prueba animada ofrecida, sin aprobar. No programado.
- 23 dic (5:44 pm), PO DECIDE: «What are you promoting?» sale justo DESPUÉS de escoger en New video (antes de la cámara o la galería), en los tres caminos. Flujo v5 (solo por chat). OJO código: Home v3 hoy pregunta el producto después del video (CreateFlowView.launchAskingProduct); hay que cambiarlo al programar.
- 23 dic (6:11 pm), PO DECIDE: la hoja «What are you promoting?» se queda COMO ESTÁ HOY en el app (se vieron 5 propuestas y se descartan). Solo cambia el momento: sale justo después de escoger en New video. El flujo v5 ya la muestra así. Sin responder: OK final del flujo v5, Bulk en Plan, quitar «+ B-roll» de la cámara de One clip, prueba animada de Selly en el corte.
- 23 dic (6:12 pm), PO: el degradado del editor (EditorBackdrop: rosa FFB3D9, lila B9C8FF, azul C2D3FF sobre HomeBackdrop) también en «Your video» y en «Selly is cutting your video». Flujo v6 (solo por chat). Selly en video necesita fondo transparente o el mismo EditorBackdrop, no blanco. Reemplaza la nota anterior de fondo claro liso para esas dos pantallas.
- 23 dic (6:18 pm), PO DECIDE los fondos: «Selly is cutting your video» = degradado Dot (HomeV2Backdrop .fade, #1B46FA a blanco, textos blancos arriba); «Your video» y el resto = degradado del editor (EditorBackdrop). Los videos de Selly ya vienen con ese azul. Flujo v6 actualizado (solo por chat).
- 23 dic (6:31 pm), PO APRUEBA el flujo v6 ("ok perfecto podemos ir implementando ese workflow ahora"). PROGRAMADO en feature/shop-board (sin TestFlight): producto justo después de New video, una sola galería, «Your video», «Selly is cutting your video» y el editor se abre solo. Ver docs/design-audit/flow-v6. También: estado del editor en EditorUIState/EditorLive (arreglo de los botones que no responden en su iPhone; falta confirmarlo en su teléfono) y las tarjetas de New video ya caben en la pantalla.
- 23 dic (6:50 pm), PO: seguir con los demás tools, el editor y Plan, conectados al flujo. Enviado por chat el mapa con sus pantallas de hoy y las pantallas de error (hoy + propuesta de un solo diseño). Espera su decisión; nada de eso está programado.
- 23 dic (7:07 pm), PO: «green screen no era así, ¿se perdió?». NO se perdió (GreenScreen*.swift sin cambios desde el build 162); el mapa omitió el fondo en vivo, el panel del editor, moverse con los dedos y Export / Save as B-roll. Mapa corregido con las pantallas aprobadas 3221:2, 3223:2, 3223:60, 3226:2, 3225:2 (la bandeja de la cámara se quitó el 8 dic a pedido de la PO).
- 23 dic, flujo v6: pruebas del iPhone verdes (run 51468364361) y fotos del simulador revisadas. Falta: OK de la PO para TestFlight y probar en su iPhone los botones del editor y a Selly en video.
- 23 dic (7:34 pm), PO: "Ok sube todo al build". BUILD 163 en TestFlight (VALID, run 51474348016, código fbc7dc5b): Home v3, flujo v6, New video a la medida, arreglo de los botones del editor. NO incluye los errores nuevos, los tools conectados ni el Plan nuevo (propuestas sin aprobar). Falta que la PO pruebe en su iPhone: botones del editor, Selly en video, editor que se abre solo, B-roll.
- 23 dic (7:37 pm), PO: actualizar el diseño del flujo de Plan. Propuesta enviada por chat (Plan_actualizado): Add videos → producto → la misma galería → Your videos → Selly 1 of 4 → Week Plan se abre solo → tu semana → el día. Espera OK; no programado.
- 23 dic (8:48 pm), PO: "Edit it myself" vuelve a llamarse **Selly Editor** y, al tocar un video, abre el editor de una vez (LocalFirstEditor.swift: mismo borrador que hace el servidor, el video sube por detrás; lo editado se guarda en el servidor cuando el proyecto está listo; Undo sigue; si no hay conexión reintenta). Límite: si se cierra CutSell del todo antes de terminar de subir, se pierden esos cambios. Programado, sin build.
- 23 dic (8:49 pm), PO: el video de apertura (cara que se asoma 2 veces y luego el carrito) no salía porque nunca se subió. Hecho en Modal desde mascot_v1_03_enter y guardado en R2 como mascot_v2_01_hide.mp4 (nombre nuevo, nada borrado). Sale sin build nuevo, en la segunda apertura.
- 23 dic (9:00–9:13 pm), PO: rechazó el rediseño del Plan ("qué diablos estás inventando"): se quedan sus pantallas de hoy. Solo el menú de Batch and Plan pasa al estilo de New video con los mismos íconos: tarjetas Single video / Multiple, cada una con su frase, sus 3 pasos y su botón de hoy (Upload one video / Start batch). Se abre sobre Tools (ya no va a otro Home). Single video termina en Week Plan. Programado, sin build.
- 23 dic (11:32 pm), PO: "Ok" a subir el build 164 (Selly Editor inmediato, menú de Batch and Plan) y a quitar la marca B-roll de la galería de Batch. Hecho.
- 23 dic: BUILD 164 en TestFlight (VALID, run 51510055155). Falta que la PO pruebe en su iPhone: Selly Editor abre de una vez y guarda, botones del editor, video de apertura, Batch and Plan.
- 24 dic (12:26–12:30 am), PO, con el build 164. Programado, SIN build: (1) Batch ya no pregunta "What are you promoting?"; (2) Green screen abre siempre en verde liso, nunca con el último fondo; (3) tocar Plan en la barra abre el menú de Batch and Plan sobre su semana; al cerrarlo queda Week Plan; (4) **Sales Mix fuera del app** (Tools, Home, guías, teleprompter, semana) con un solo interruptor, `SalesMixFeature.visible`; sus pantallas y el motor se quedan por si vuelve; (5) un video sin voz ofrece **Save as B-roll** (BrollSaved.swift: no copia el video; lo pone primero al escoger B-roll y en el álbum "CutSell B-roll" de Fotos); (6) Edits ya no queda debajo de la hora; (7) "Ready" se lee. DISEÑO enviado, espera OK: producto por video en Edits (sugerido por Selly, uno por uno o varios a la vez) y en el editor (+ Product).
- 24 dic, revisión: el primer arreglo de "Edits debajo de la hora" (medía la pantalla) dejaba Plan en blanco con su menú abierto; se vio en las fotos del simulador antes de cualquier build y se cambió por uno sin medidas (la lista se corta debajo de la hora). El menú de Plan se abre 0,2 s después de la pantalla.
- 24 dic (4:37 am), PO: "Si" al diseño del producto por video y a un solo build con todo. Programado: VideoProduct.swift (Edits › Processing: ✓ producto / sugerencia con Confirm / + Product; "Add products" marca varios; también antes de subir), + Product en el editor y en la selección de Ready, y el video toma el nombre del producto cuando está listo solo si tenía nombre automático (los viejos no se tocan solos). Pruebas de la app verdes.
- 24 dic (5:33 am): BUILD 165 en TestFlight (VALID, run 51563869032). Falta que la PO pruebe en su iPhone: producto por video en un Batch real, menú de Plan, green screen en verde, Save as B-roll con un video real, y lo pendiente del 164 (Selly Editor, botones del editor, video de apertura).
- 24 dic (5:47–8:07 am), PO, con el build 164. Programado, SIN build: (1) un video sin voz se puede eliminar (Delete en su fila de Processing; "Delete video" en vez de Retry en su pantalla; no toca sus Fotos); (2) Edits sin el logo de CutSell; (3) "Selly is cutting your video" = Selly acostada editando con el teléfono, en loop (mascot_v3_01_editing.mp4, hecho en Modal del clip nocturno, 0 créditos). La versión larga (se para, trae el carrito y se graba) la PO no la quiso. Lista de Processing comprobada en el simulador (dos fotos).
- 24 dic (8:12 am), PO: "si" al build. BUILD 166 en TestFlight (VALID, run 51596638326, 8:51 am): Selly acostada editando, Delete en videos sin voz, Edits sin logo; trae todo lo del 165. Pruebas verdes. Falta que la PO lo pruebe en su iPhone.
- 24 dic (9:53 am), PO, probando el build 166. Programado, SIN build: (1) Selly AI PRO con candado y "Coming soon" en Home; el chat no se abre para nadie (`SellyPro.open`); (2) cámara de cabeza en iPhone 17: su cámara de enfrente viene montada en vertical (0°, no 90°; Apple, foro 813548) y el arreglo del 21 dic la volteaba; ahora CameraUpright decide el giro en green screen, cámara normal, Split y Clon; (3) los tools abren directo, sin la pantalla "Editing with…": Clean Cut = la hoja New video, B-roll = producto → cámara, Green screen, Split y Shop board; ✕ regresa a Tools; (4) eliminada "Before you record"; (5) la barra dice Edits (antes Videos).
- 24 dic (11:04 am), PO: "si" al build. BUILD 167 en TestFlight (VALID, run 51620966132, 2º intento; el 1º no consiguió Mac), 11:31 am. Falta que la PO pruebe en su iPhone 17: green screen y cámara derechas, cada tool abre directo y ✕ regresa a Tools.
- 24 dic (1:47 pm), PO: iconos de Home = opción A (3D en tonos de azul) para New video y Selly Editor; Ask Selly se queda con el suyo. Rehechos con Blender con los mismos movimientos: One clip, Many clips y B-roll de la hoja New video (también los usa Batch). Los anteriores quedan en git (ba664cbb). SIN build todavía.
- 24 dic (2:59 pm), PO: "en el menu new video se queda como estaba". Devueltos los iconos animados y los fondos de color de esa hoja (y de Batch, que usa los mismos). La opción A queda solo en Home: New video y Selly Editor.
- 24 dic (3:20 pm), PO: "ok con el boton rosado tu favorita ok" = la cámara de New video en Home lleva el lente rosado (blanca, aro azul). OK para el build 168.
- 24 dic (5:10 pm), PO: la cámara de Green screen (Tools) ya sale derecha en su iPhone. El aviso de las 5:06 pm ("sigue saliendo al revés") era con el build 166 (registros del servidor); el arreglo entró en el 167. Sin cambio de código. Falta que confirme el video grabado y la cámara normal, Split y Clon.
- 24 dic (4:11 pm): BUILD 168 en TestFlight (VALID, run 51664125177, 2º intento). Iconos nuevos de Home; trae todo lo del 167 (cámara del iPhone 17, tools directos, candado de Selly AI PRO), que la PO aún no ha confirmado en su iPhone.
- 24 dic (5:16 pm), PO: "el split screen.. vamos a sacarlo.. de todas las pantallas hasta nuevo aviso". Split screen apagado con `SplitScreenFeature.visible=false` (AllToolsView.swift): fuera de Tools (y su búsqueda), del menú Create with y del botón "Split" de la cámara. Las pantallas y el código se guardan. "Split" del editor (cortar un clip) es otra cosa y se queda. Pruebas OK (CI 51676912535); Tools visto en simulador; la foto de la cámara no salió (falta verla). SIN build.
- 24 dic (9:01 pm): BUILD 169 en TestFlight (VALID, run 51704405777), OK de la PO ("Si", 8:48 pm). Split screen fuera de todas las pantallas. Falta que lo confirme en su iPhone.
- 25 dic (1:47 am), PO (build 169, editor › + Product): la hoja "Which product is this?" (lista con círculos y Save) no va; "ponle el menú que tenemos de pregunta, donde se escribe y se puede agregar o cambiar el nombre". Ahora + Product (editor, Edits › Processing, Ready › Select y Products) abre la misma hoja "What are you promoting?" de New video: buscar o escribir, agregar producto nuevo y un toque guarda. NUEVO: lápiz en cada producto para cambiarle el nombre (solo aquí). Lo que sugiere Selly sale arriba con Confirm. SIN build.
- 25 dic: + Product con la hoja "What are you promoting?" probado (CI 51742375611 OK, fotos del simulador OK). Falta el OK de la PO para el build 170. PO (1:48 am): CutAI ahora usa botones blancos con relieve en la barra del editor, como los nuestros del build 62 (29 oct), que se quitaron el 19 dic (faf2f182). Se le ofreció volver a ponerlos; sin respuesta aún.
- 25 dic: propuesta de botones 3D nuestros (build 62) en la barra del editor, con las herramientas e íconos de ahora. Solo en rama de fotos; código en docs/design-audit/editor-v6/botones-3d.patch. Espera el OK de la PO.
- 25 dic (7:20 am): la PO aprobó los botones 3D ("Si") y el build 170. Barra del editor: cada herramienta en su botón blanco con relieve, la abierta en azul, volver en azul, Delete fijo en rojo; mismas herramientas, orden e íconos.
- 25 dic (8:00 am): BUILD 170 en TestFlight (VALID, run 51787744706; pruebas 51784131905 OK), OK de la PO ("Si", 7:20 am). Botones 3D en la barra del editor y + Product con "What are you promoting?" y lápiz. Falta que lo confirme en su iPhone.
- 25 dic (2:18 pm), PO: "quiero quitar el logo y solo dejar el texto shopboards". Pantalla Shop boards: sin logo y sin la línea "Your boards, saved as you make them."; solo el título. Antes pidió "crear bien lo de shop board": se le dio la lista de fallas (Wear it tapa la cara con 5+, lo agregado se amontona, textos de fábrica, un solo link, 2 estilos, ••• tapa el título) y se esperan ejemplos o "propón tú". SIN build.
- 25 dic (2:25 pm), PO: "que paso con el logo de cutsell en la pantalla principal? … enviame una imagen antes de ejecutar". Salió con el Home v3 (22 dic): ese diseño no lo traía y no se le avisó. Propuesta en imagen (solo chat): logo de la marca con lo negro en blanco (36 pt) en la fila del botón de perfil, saludo debajo (22 pt), Selly del mismo tamaño 44 pt más abajo, New video 112→96, tarjetas 160→138, íconos 70→62 y cámara 124→108. ESPERA OK, sin código.
- 25 dic (2:38 pm), PO: "ese no era el logo". El último logo de Home es `cutsell_logo_white3d.png` (blanco 3D, sin carrito, el de los builds de antes del 22 dic; la app lo baja con DesignAssetStore). Imagen corregida con ese, mismas medidas (~150 pt de ancho). ESPERA OK, sin código.
- 25 dic (2:40 pm), PO: "los botones deben ser mas pequenos para darle mas aire al video y que no choque tanto con las letras arriba". Propuesta v3 (402×874): panel desde y=542 (hoy 450), New video 80 pt (cámara 90, título 21), tarjetas 110 pt (íconos 48, nombre 15, línea 12), márgenes 18 / 10 / 12; Selly mismo tamaño, 92 pt más abajo; cabeza ~85 pt bajo el saludo. ESPERA OK, sin código.
- 25 dic (2:41 pm), PO: "el logo de cutsell mas pequeno se ve muy grande". Propuesta v4: logo de 151 a 104 pt de ancho, centrado con el botón de perfil; lo demás igual que v3. ESPERA OK, sin código.
- 25 dic (2:45 pm), PO: el "Good afternoon" se siente muy largo y los saludos no cambian con el reloj; pide los de antes ("up late, Swanny"). Causa: Home v3 (22 dic) trae solo Good morning/afternoon/evening y lo calcula al dibujar la pantalla, no vigila el reloj. Propuesta (imagen en chat): 5–12 "Early bird, <nombre> 🐦", 12–18 "Afternoon ☀️", 18–22 "Evening 🌙", 22–5 "Up late 🦉"; línea 2 de SellyGreeting.secondOptions (fecha, día y hora). ESPERA OK, sin código.
- 25 dic (3:00 pm), PO: "perfect" → Home programado como la imagen aprobada: logo blanco 3D (104 pt) en la fila del perfil, saludos por la hora (Early bird / Afternoon / Evening / Up late) que siguen el reloj cada minuto, línea 2 por hora, día y fecha, botones más pequeños (New video 80, tarjetas 110) y Selly más abajo del mismo tamaño. SIN build. La corrida 51835395271 (Shop boards) falló solo en testKeptPartsAreJoinedIntoOneVideo (173 s, simulador lento, no toca este cambio); se repite con esta.
- 25 dic (4:04 pm): pruebas OK (CI 51840430764, 2.ª vuelta; la 1.ª se pasó de tiempo en testGreenScreenBackdropAndNoPerson, simulador lento). Foto del simulador del Home OK en medidas y textos (sin Selly ni logo: el simulador no baja esos archivos). Falta el OK de la PO para el build 171 (Home + Shop boards sin logo).
- 25 dic (4:29 pm), PO: "podemos hacer que cambie los tonos del cielo… atardecer, anochecer, early morning con un azul mas claro… el grande del fondo". Propuesta en imagen (chat): 4 cielos (temprano azul claro, día = el de hoy, atardecer morado → rosa → durazno, noche azul marino) por la salida y puesta del sol (SunClock). El cielo de hoy viene DENTRO de los videos de la mascota: hay que recortar los 11 clips (fondo conocido por fila, prueba buena en el idle), 0 créditos, archivos nuevos en R2 sin borrar los de ahora. ESPERA OK; el build 171 (Home + Shop boards) también espera OK.
- 25 dic (4:31 pm), PO: "las letras del logo estan mal cortadas". El archivo original (cutsell_logo_white3d.png) traía restos de su fondo morado entre las letras. Recortado otra vez letra por letra (0 créditos) → `HomeV3_logo` dentro de la app (624 px; ya no depende de la descarga). Imagen de los 4 cielos rehecha con él. El original en R2/S3 no se tocó. SIN build.
- 25 dic (4:37 pm), PO: "elimina el azul claro… solo nos quedamos con el azul normal del afternoon para early bird". Quedan 3 cielos: día (el de siempre), atardecer (75 min antes a 40 min después de la puesta) y noche (hasta la salida), por SunClock sin permiso de ubicación. `HomeSky.swift`; 22 clips nuevos hechos de los originales de fondo verde (0 créditos), en S3 (2026-12-25/skies_v1.tar) y R2 (mascot_*_sunset/_night.mp4, run 51852292543, tamaños iguales, nada borrado). Hora y batería en blanco con cielo oscuro (StatusBarInk). Mientras bajan los clips se queda el día. SIN build.
- 25 dic (4:53 pm), PO: "el azul deberia estar en el atardecer too.. solo night se queda como cambio". Quedan 2 cielos: el azul de siempre todo el día y la noche (40 min después de la puesta hasta la salida). Los 11 clips *_sunset.mp4 quedan en R2 sin uso (no se borran sin permiso) y la app no los baja. SIN build.
- 25 dic (5:41 pm), PO pregunta qué se siente "off" del Home para verse comercial y pide verlo en una pantalla. Propuesta en imagen (chat): fuera Ask Selly del Home (queda en Tools con candado), en su lugar "Your last video" con foto y estado (Ready / Editing %; sin videos = Batch and Plan), Selly Editor con "Edit it your way" en vez de "Free", imagen a la izquierda y texto a la derecha. ESPERA OK, sin código. Build 171 sin OK todavía.
- 25 dic (5:42 pm), PO: "deja el ask selly que se vea que viene pronto". Dos propuestas en imagen (chat): A = dos tarjetas (Selly Editor "Edit it your way", Ask Selly con "🔒 Coming soon" en azul claro), mismo aire; B = lo mismo en 84 pt + fila "Your last video" (54 pt) con su estado, Selly 34 pt más arriba. Sin la etiqueta negra PRO. ESPERA OK, sin código.
- 25 dic (5:45 pm), PO: PRO se queda en Ask Selly porque es el plan alto, con la edición más automatizada. Imagen A/B corregida: PRO junto al nombre + "🔒 Coming soon"; tarjetas 166 / 188 pt. ESPERA A o B.
- 25 dic (5:46 pm), PO: "a" → opción A programada: tarjetas con la imagen a la izquierda (166 / 188 pt), Selly Editor "Edit it your way", Ask Selly PRO + "Any change you want" + "🔒 Coming soon". SIN build.
- 25 dic (5:47 pm), PO: "any change you want… está off": Ask Selly es una automatización donde pega el video que le inspira y copia el formato de edición; pide otra frase. Propuestas (imagen en chat): 1 "Paste a video, copy its style" (recomendada), 2 "Edit like the videos you love", 3 "Love a video? Copy its edit". ESPERA elección.
- 25 dic (6:08 pm), PO: "no dejalo como esta actualmente en la app.. ask selly pro y lo que dice actualmente". Ask Selly vuelve a sus palabras: "Ask Selly", "🔒 PRO" en la esquina y "Coming soon"; se queda la forma de la opción A (imagen a la izquierda). Pruebas de la A OK (CI 51859616902). SIN build.
- 25 dic (7:22 pm): BUILD 171 en TestFlight (VALID, run 51865730943, 2.º intento; el 1.º no consiguió Mac), OK de la PO ("ok dale abuild", 6:13 pm). Home: logo limpio, saludos por la hora, botones pequeños, cielo de noche, tarjetas opción A con Ask Selly PRO / Coming soon. Shop boards solo con el título. Pruebas 51862422670 OK. Falta que lo confirme en su iPhone (sobre todo Selly de noche y la hora en blanco).
- 25 dic (7:53 pm), PO en su iPhone con el build 171: "Sigue en lo mismo, no cambio color" y un minuto después "Oh si ya cambio". El servidor muestra que la app pidió los archivos a las 7:51:04 pm: los clips de noche tardaron ~2 min en bajar la primera vez (después quedan guardados). Sin cambio de código. Falta que confirme bordes, hora en blanco y movimiento.
- 25 dic (7:56 pm), PO: "los botones del menu todo deberia cambiar a negro, lo que esta en letras negras blancas, para que el app se sienta night time". Propuesta en imagen (chat): panel #070A1C, tarjetas y barra #141A38 con borde #232B55, textos blancos / #A9B2D6, botón activo #26336B, PRO en blanco; New video sigue azul. Hoy la barra ya se oscurece de noche en Tools y Selly (CSTabBar.dark), no en Home, Edits ni Plan. ESPERA OK y si Edits y Plan también.
- 26 dic (7:26 am), PO: "Quitar el logo… en plans. Y los links no estan funcionando en story board". (1) Plan solo con el título. (2) Link de Amazon (a.co): causa PROBABLE, no comprobada: Amazon pide "Continue shopping" a cada visitante nuevo y el navegador oculto era nuevo cada vez. Ahora la página se muestra si Amazon lo pide o si tarda 12 s; ella toca (la app nunca contesta ese control) y las fotos llegan solas; el navegador guarda las cookies; siempre está "Add from my gallery". Pantalla nueva sin diseño en Figma. (3) Error propio: la hora y la batería salían en blanco sobre Plan claro; ahora solo en Home de noche. Pruebas 51948827905 OK, foto de Plan OK. FALTA probar en su iPhone el link real y la hora de noche. SIN build.
- 26 dic (12:02 pm), PO: la pantalla de Amazon "no es nueva, esto estaba y funcionaba". Correcto: "Amazon link" existe desde el build 143 (c6c254aa, 9 dic) y su lector no cambió hasta hoy, así que lo que cambió está fuera de ese archivo (probablemente la respuesta de Amazon; sin comprobar: Amazon no se puede abrir desde aquí ni desde el navegador integrado). Si Amazon responde normal, el flujo es el mismo de antes; su página solo aparece si pide el control o tarda 12 s.
- 26 dic (12:33 pm): BUILD 172 en TestFlight (VALID, run 51980029594, 2.º intento; el 1.º no consiguió Mac), OK de la PO ("si", 12:06 pm). Plan solo con el título, link de Amazon, hora oscura fuera de Home. Pruebas 51948827905 OK. FALTA que pruebe en su iPhone el link a.co y la hora de noche.
- 26 dic (1:03 pm), PO: "si ya lo del link funciona" → link de Amazon CONFIRMADO en su iPhone (build 172). Pide rediseñar Plan y Shop board: primero imágenes, sin código.
- 26 dic (1:04 pm), PO: el link de Amazon ya funciona en su iPhone (build 172). Pide rediseñar Plan y Shop board, todo el flujo, alineado con lo actual. Primero imágenes para su OK.
- 26 dic: propuesta de rediseño de Plan (6 pantallas) y Shop board (6 pantallas) enviada en imagen por chat, alineada con Home (fondo limpio, tarjetas blancas, un botón azul). Plan: Week Plan en dos pasos (videos → cuándo). Shop board: lista de 2 columnas, ••• fuera del board, sin CUTSELL / YOUR BRAND de fábrica, barra de botones, y NUEVO: un link por producto en Share. ESPERA OK, sin código.
- 26 dic (1:30 pm), PO: primero solo Plan, cada pantalla de hoy al lado de la propuesta y el flujo de hoy contra el nuevo. Enviado por chat (Plan_flujo + 5 comparaciones con fotos reales del simulador). Cambio de flujo propuesto: con la semana hecha, Plan abre directo sin el menú de Batch and Plan (hoy sale siempre, pedido por la PO el 24 dic); con la semana vacía el menú sigue igual. Week Plan en dos pantallas. ESPERA OK, sin código. Shop board después.
- 26 dic (3:04 pm), PO: rediseñar "Plan vacío", Week Plan con íconos que se vean para que no quede vacía. Imagen con A (calendario 3D grande + Single video / Multiple dentro de la pantalla, sin el menú encima) y B (calendario + 3 pasos). ESPERA A o B.
- 26 dic (3:15 pm), PO pregunta qué hacen los días y Week Plan en la A. Se propone la A sin la tira de días cuando la semana está vacía y con la frase de hoy "Pick your videos, we set the times". ESPERA OK.
- 26 dic (3:20 pm), PO: "Multiple" debe referir a los batch. En la imagen, Multiple pasa a llamarse Batch (Up to 10, then plan). Propuesto el mismo nombre en el menú Batch and Plan. ESPERA OK.
- 26 dic (3:24 pm), PO: "y que sigue despues muestrame el flujo". Enviados dos caminos desde Plan vacío: Week Plan (videos → cuándo → semana → Plan → día) y Batch / Single video (galería directa → Selly edita → Edits con producto → aviso "Plan week" → cuándo, con los videos ya escogidos). ESPERA OK, sin código.
- 26 dic (3:34 pm), PO: en Plan vacío van por secuencia: Single video y Batch arriba (Add videos), Week Plan abajo (Ready to schedule). Imagen Plan_en_orden con y sin videos listos. ESPERA OK.
- 26 dic (3:56 pm), PO pide el flujo después de esas pantallas. Enviado Plan_flujo_final: 9 pasos con videos nuevos (Batch / Single) y 3 con videos ya listos (Week Plan). ESPERA OK, sin código.
- 26 dic (5:05 pm), PO: por qué Batch no usa la pantalla de processing de los otros tools ("Selly is cutting your video"). Comprobado en el código: Single video en Plan sí la usa; Batch abre la hoja "being edited" (Figma 1134:4635). Propuesto en imagen: la misma pantalla de Selly para Batch, con "2 of 4 ready" y sus videos; al terminar abre "When to post". ESPERA OK, sin código.
- 26 dic (5:06 pm), PO: "falta algo del paso 3 al paso 4". Interpretación (sin confirmar): entre Selly y "When to post" faltaba ver los videos terminados y su producto. Propuesta en imagen: pantalla NUEVA "Your 4 videos are ready" (reproducir, Edit, + Product) con "Plan week · 4 videos". ESPERA OK, sin código.
- 26 dic (5:15 pm), PO: a dónde abre Edit en el paso 4. Respuesta: el editor de siempre (EditorV4View) con ese corte; ‹ vuelve a "Your 4 videos are ready". OJO, encontrado leyendo el código: si un video planeado se edita después de que se preparó de noche (PostExporter.localFile no se invalida), se publicaría la versión vieja. Arreglar al programar Plan.
- 26 dic (5:20 pm), PO: "exacto debe salir la hoja que ya tenemos": en el paso 4, + Product abre "What are you promoting?" (AssignProductSheet), no la vieja "Which product is this?". Se empieza a programar Plan (7 pasos). SIN build hasta su OK.
- 26 dic (5:21 pm), PO: el paso 5 no deja escoger qué video va qué día y asume que son los 4 recién editados. Cierto. Propuesto en imagen: "I pick the days" (toca un día, toca los videos; salen TODOS los listos; hora por video) y "Automatic" (como hoy, con ✕ y +). Falta dibujar Post on en "I pick the days". ESPERA OK; código aún no tocado.
- 26 dic (5:25 pm), PO: "esta loquera... ese plan que hiciste de la planeacion": rechaza el paso 5 con pestañas. Nueva propuesta: Week Plan = una sola pantalla con los 7 días y un + en cada uno; el + abre "Ready to post" (Edits › Ready); se guarda solo, sin Build plan ni pantalla aparte de This week. "Fill it for me" = reparto automático de hoy. ESPERA OK, sin código.
- 26 dic (5:32 pm), PO: Edits es donde se organizan los videos listos. Se quita la pantalla "Your 4 videos are ready". Flujo en 4 pasos enviado en 4 imágenes (Plan_paso_1..4): 1 Batch/Single → Selly; 2 caen en Edits › Ready; 3 Week Plan con + por día (lista de Edits › Ready); 4 publicar desde Plan → Edits › Posted. ESPERA OK, sin código.
- 26 dic (5:57 pm), PO: el processing de Batch debe ser la pantalla que ya existía: hoja "Your 4 videos are being edited" → Go to Edits → Edits › Processing con cada video. Se retira la idea de Selly para Batch (yo la entendí mal); Single video sigue con Selly como hoy. Pasos 1 y 2 corregidos y enviados.
- 26 dic (6:07 pm), PO: "por qué otra vez el processing ese?" → fuera la hoja vieja "being edited". Batch: pantalla de Selly → botón Go to Edits → Edits › Processing → Ready. Imagen Plan_paso_1 corregida. ESPERA OK, sin código.
- 26 dic (6:08 pm), PO: en la selección faltan Overlap audio y Auto Zoom. Hoy salen en una hoja aparte después de Create (showingStyle); propuesto: los dos interruptores en la misma galería de Batch / Single de Plan, sin hoja aparte; valen para todos los videos del grupo. ESPERA OK.
- 26 dic (6:10 pm), PO: el menú de abajo de la galería es "horrible", rediseñar la plantilla. Enviadas A (una pantalla, opciones como botones con ícono) y B (escoger → "Your 4 videos" con opciones, como New video). ESPERA A o B.
- 26 dic (7:22 pm), PO manda capturas del Batch de Cut AI: todo en 1 pantalla con pop-ups, y pueden unir varios clips en un video dentro del batch (a nosotros nos falta). Propuesta propia (Batch_una_pantalla): pantalla Batch; pop-ups Add (Videos / Join clips), galería y Join clips (ordenar, quitar, agregar); Overlap audio y Auto Zoom en la pantalla; producto debajo de cada video; Create → Selly → Edits. NUEVO: Join clips dentro de Batch (hoy combine y bulk existen por separado en CreateFlowView, no mezclados). Reemplaza las galerías A/B. ESPERA OK, sin código.
- 26 dic (7:25 pm), PO: falta el flujo de Single video. Enviado Single_video_flujo: misma pantalla única que Batch, para un video (Add → galería en pop-up → video grande, + Product, Overlap audio, Auto Zoom → Selly → Edits › Ready). ESPERA OK, sin código.
- 26 dic (7:26 pm), PO: "eso no fue lo que pedí". Interpretación (sin confirmar): faltaba el camino Single video DENTRO de Batch (pop-up Add → Single video → galería → cada uno en su lugar). Enviado Batch_con_Single_video. SIN código.
- 27 dic (1:01 am), PO: el pop-up Add de Batch debe ser dos cuadros lado a lado, como en Plan. Corregido en Batch_con_Single_video y Batch_una_pantalla. SIN código.
- 27 dic (1:03 am), PO: "esa es la parte de batch, vamos a conectar la de plan con este sistema". Enviado Plan_conectado_con_Batch: Edits Ready > Week Plan > pop-up Ready to post > pop-up de un video (dia, hora, red, Remove) > Plan de hoy > pop-up Share (reemplaza la pantalla del dia). Falta su OK. SIN código.
- 27 dic (1:05 am), PO: "revisa que falta para conectar". Revisado leyendo código (app y server feat/match-v1), NO probado. Enviado Plan_lo_que_faltaba (6 pantallas). SIN código.
  - Pantallas que faltaban: otras semanas + campana de avisos (el interruptor vivía en This week > Settings), aviso "Plan week" con los nuevos primero (New), Edits > Select > Which day?, sin videos listos, no publicado ayer (hoy el server suelta los slots pasados al reconstruir), todo publicado.
  - Por programar: producto por video (CreateJob lleva UN producto para todo el envío), Join clips mezclado con sueltos (work() trata combine y bulk por separado), hora para varios videos el mismo día sin chocar, puertas viejas que abren PlanMyWeek/PlanWeek/PlanDay (aviso, recordatorio, guía, Edits, Export, producto), permiso de avisos al poner el primer video.
  - Fallos vistos en código: (1) confirmAndPost marca Posted ANTES de preparar el video; si falla, queda Posted sin publicarse. (2) PostExporter reutiliza el archivo viejo si el video se editó después.
  - Server: por lectura, /v1/plan/schedule, move y remove bastan; no hace falta deploy.
- 27 dic (1:16 am), PO: "revisa los fallos y corrigelo y haz el build entonces juntos todo" = OK para programar Batch + Single + Plan (con las 6 pantallas) y para ese build de TestFlight.
- 27 dic (madrugada): programado Plan + Batch + Single + Week Plan + Share + las 6 pantallas (docs/design-audit/plan-batch). Los 2 fallos corregidos: Share marca Posted solo cuando el video ya está en Fotos; abrir el editor borra el archivo preparado de noche. Pruebas: 278, 0 fallos (run 52070433080). 20 fotos del simulador revisadas. NO probado en un iPhone: subir un Batch real (con clips unidos), el aviso Plan week, publicar en TikTok/Instagram, avisos.
  - Tools > "Batch and Plan" abre ahora Plan. Tocar Plan ya no abre ningún menú. Las pruebas de UI viejas (Build24UITests, Plan my week) quedaron desactualizadas; no corren en el CI de unidad.
  - Pedido TestFlight (OK de la PO 1:16 am).
- 27 dic (2:36 am): build 173 VALID en TestFlight (run 52075114512). Falta que la PO lo pruebe en su iPhone. Fotos enviadas: App_Batch_y_Single, App_Plan.
- 27 dic (3:07 am), PO probó el build 173: "todo está mal". Causas confirmadas (código, log del build y del server):
  - TikTok: TIKTOK_CLIENT_KEY está vacío en el build, así que la app solo abría TikTok SIN el video y lo marcaba Posted (3 marcados a las 2:59-3:01 am sin publicarse). Arreglo: hoja de compartir del iPhone con el archivo; Instagram abre en el video; Posted solo si ella dice "Yes, posted". NO probado en iPhone.
  - Export > Add to Plan abría Week Plan sin el video (y detrás del editor si venía de un corte nuevo). Arreglo: pide día y hora ahí mismo.
  - Plan no enseñaba cuáles se publicaron ni dejaba deshacer; Edits no enseñaba el día. Arreglo: lista + Not posted; etiqueta del día en Edits.
  - Plan con algo programado escondía Single/Batch/Week Plan. Arreglo: salen siempre.
- 27 dic (3:09 am), PO: "¿sera dividir en boton batch y un boton para plan? mejor?" Recomendado que sí; mockup antes de programar.
- 27 dic (3:22 am), PO "si" a separar Batch y Plan: programado (pestaña Batch, Plan = semana). Falta probar y OK para el build.
- 27 dic (3:25 am): enviado mockup Batch_y_Plan_separados (barra Home · Edits · Batch · Plan · Tools; Plan = tu semana directa). Espera su OK; SIN programar.
- 27 dic (3:26 am), PO: "muestrame todo el flow completo de cada uno". Enviados Flujo_Batch (8 pasos) y Flujo_Plan (8 pasos + 4 casos). Pendiente: su OK, si Single video lleva entrada propia, y OK del build.
- 27 dic (3:32 am), PO: "plan lo habiamos hecho bonito... la entrada inicial de plan no era esa.. la forma de agregar, nombre tampoco". Restaurada la entrada aprobada (Single video · Batch · Week Plan) y la pantalla Week Plan. Sin build.
- 27 dic (3:34 am), PO: "exacto habia una coneccion interna entre plan y batch eso se debe mantener". Entrada de Plan confirmada. Un solo Batch compartido entre la tarjeta de Plan y el botón de la barra; al terminar, aviso Plan week > Week Plan con esos videos primero (New).
- 27 dic (3:36 am), PO: "solo siento que te faltaba era poner la pantalla 1 de esto" = flujos de Batch y Plan aceptados, con la entrada de Plan de primera (tarjeta azul como en la app). Ya está en el código.
- 27 dic: pruebas de la app en verde (279, 0 fallos, 1 omitida; run 52082149813) y 9 fotos del simulador de Plan/Batch revisadas. Falta: OK de la PO para el build y probar TikTok en iPhone real.
- 27 dic (8:58 am), OK de la PO: build 174 en TestFlight (VALID, run 52119258642). 9:08 am PO: "falto una pantalla en batch": en las fotos faltaban el pop-up "Add to your batch", la galeria, Join clips, + Product y Selly; estan en el codigo. En el dibujo del flujo tampoco salia + Product. Fotos nuevas pedidas: run 52120544848.
- 27 dic: fotos nuevas de las 9 pantallas de Batch revisadas (runs 52120544848 y 52126288850; la galeria salio vacia en la primera y bien al repetir).
- 27 dic (10:51 am), PO con build 174: "el editor no esta respondiendo... no responde los botones de nada". ABIERTO. Servidor: el borrador abrio bien 15:50:22 UTC y despues ninguna peticion. El editor casi no cambio desde el 172; su iPhone paso de iOS 27.2 a 27.4. Prueba de toques con el codigo de hoy en iOS 27 lanzada (rama probe/editor-taps).
- 27 dic (11-12 h): editor sin responder en 174 = la misma falla del 22 dic (grabacion revisada: los toques llegan, la linea de tiempo se redibuja, el menu y los paneles no). En el build 163 si edito a mano; despues no hay ediciones a mano en el registro. Cambio: los objetos del editor (estado, reproductor, grabadora, export) viven junto al modelo (EditorParts), y el menu y los paneles se redibujan solos. SIN confirmar en iOS 27: las Macs de GitHub no lo tienen disponible.
- 27 dic (12:43 pm), PO: "ok" al build del arreglo del editor, si las pruebas salen bien (toques 52146079635, unitarias 52146074926, commit 34d5d18a). Seguro nuevo: si un toque no se redibuja en 0,35 s, el editor se monta otra vez con lo mismo. Correccion: la pista de "la app ocupada 30 s" era falsa (Mac de prueba lenta; sin bucle).
- 27 dic (tarde): arreglo del editor enviado a TestFlight (run 52159915787), OK de la PO 12:43 pm. Unitarias verdes (run 52156026507). Toques en simulador iOS 26: Adjust, Edit, Green screen, Captions y sonido abren; con un editor que nunca se redibuja (seguro) abren Adjust, Edit, Green screen y Captions; el video con muchos cambios no se pudo probar (la Mac se quedo sin tiempo). Falta confirmarlo en su iPhone (iOS 27.4). De paso: una letra de kit igual a una de CutSell ya no se rechaza.
- 27 dic (3:00 pm): BUILD 175 en TestFlight (VALID, run 52159915787). Falta que la PO confirme el editor en su iPhone; si algo no se redibuja queda "editor_not_redrawn" en el reporte de diagnostico.
- 27 dic (3:08 pm), PO, build 175: el panel de Green screen ya abre, pero "no puedo mover el video". Causa: (1) en pausa el cuadro no se volvia a dibujar (ir al mismo segundo no redibuja); (2) al soltar, la vista previa usaba la posicion vieja. Arreglado en codigo, igual para las copias de Duplicate; sin build.
- 27 dic (3:09 pm), PO (2 fotos): los mensajes del editor ("Tap ◇ to keep this framing", zoom, avisos) salian con letra blanca sobre blanco → barra oscura fija con letra blanca en todos (EditorHUD). 3:10 pm PO: el recorte solo se mueve en play, "no se puede mover si esta en pausa? mejor?" = SI, asi queda en codigo. Sin build.
- 27 dic (3:13 pm), PO: en el editor cambiar "Style" por "Auto Zoom" (sin titulo Style adentro), quitar el submenu "Edit" (repetia Split/Delete/Duplicate), sacar todo a una sola fila en el orden de CapCut. Imagen enviada (Menu_editor.png), espera OK antes de programar.
- 27 dic (3:37 pm), PO manda 4 capturas de CutAI con el orden de la barra → PROGRAMADO: una sola fila Split·Audio·Delete·Extract·Text·Overlay·Captions·Duplicate·Speed·Volume·Adjust·Mirror + lo nuestro: Rotate·Auto Zoom·Green screen. Sin "Edit"; "Style" = "Auto Zoom"; Audio queda con Voice Over y Music; al tocar un clip sigue la misma fila (Mute esta en Volume). "To overlay" no existe en CutSell, no se agrego. Pruebas de green screen en pausa y mensajes: verdes (52164811795).
- 27 dic (4:07 pm), PO: "Ok" al build 176 (menu nuevo, green screen en pausa, mensajes legibles), si el menu pasa las pruebas. La primera compilacion fallo por un nombre; corregido.
- 27 dic (4:08 pm), PO: "los botones debajo del video no necesita un rediseño?" → propuesta enviada (Botones_debajo_del_video.png), espera OK. 4:15 pm PO: "esta prohibido en las politicas de Amazon lo que hacemos en Shop board con los links?" → revisado el Associates Program Policies: el link esta bien; traer las fotos del link NO (WebView de Amazon, extraer, guardar y alterar imagenes). Recomendado quitarlo y usar fotos propias. ESPERA su decision.
- 27 dic (4:21 pm), PO: "que puede rechazar Apple y por que" → revision en docs/design-audit/app-review/README.md. HALLAZGO: el aviso de IA dice que Claude no recibe imagenes y si las recibe (B-roll, My idea). Sin cambios de codigo; espera su OK.
- 27 dic (4:33 pm), PO: "pues eliminemos lo del amazon link" → quitado del codigo: la tarjeta "Paste an Amazon link", AmazonLinkReader.swift y sus textos y pruebas. Las fotos del Shop board entran solo por "Add photos"; su link de afiliado se sigue escribiendo al publicar. Va en el build 176: la corrida 52171739976 no probo nada (el simulador de GitHub se colgo antes de empezar) y hay que repetir las pruebas de todos modos. Fotos del menu nuevo (run 52171743858) revisadas: orden correcto.
- 27 dic (5:17 pm): unitarias verdes (277, 0 fallos, 2 omitidas; run 52176263909, commit 5eb289ce) y fotos de Add products sin la tarjeta de Amazon (run 52176267580). Build 176 enviado a TestFlight desde ese commit (OK de la PO 4:07 pm; Amazon 4:33 pm). Falta VALID.
- 27 dic (5:09 pm), PO: "ok" a arreglar los otros dos rojos de App Store. Hecho en codigo, NO va en el 176: (1) aviso de IA y politica dicen que Claude ve imagenes fijas (cuadros del zoom en zoom_vision.py, B-roll, captura de My idea); el permiso se vuelve a pedir una vez (clave v2). (2) escondidos hasta que funcionen: Ask Selly (Home), Voiceover (Tools), Connections (Perfil) y My styles (My kit). Pendiente: pruebas, fotos a la PO y su OK para otro build.
- 27 dic (5:16 pm), PO: quiere una funcion nueva de Voiceover "como el de broll", respetando la secuencia en que se ponen los videos y accion vs lo que se dice. Propuesta explicada en el chat; nada programado.
- 27 dic (5:19 pm), PO: "lo de coming soon se queda igual, estamos en TestFlight; eso va a salir antes de la app ser publicada" → devuelto todo como estaba (Ask Selly, Voiceover, Connections, My styles). Queda solo la correccion del aviso de IA y la politica. PENDIENTE para antes de publicar en la tienda: terminar o esconder esos "Coming soon".
- 27 dic (5:29 pm): BUILD 176 en TestFlight (VALID, run 52180026883).
- 27 dic (5:28 pm), PO, Voiceover: hay clips que corren mientras se cuenta algo que no nombra lo que se ve (caminar por la calle). Propuesta: tipo "accion" (frase con su momento) y tipo "ambiente" (corre seguido, en orden, sin cortes; en duda = ambiente). Espera su OK; nada programado.
- 27 dic (5:36 pm), PO: el boton 1080p/4K del editor esta de mas porque ya esta en Export → quitado (la eleccion sigue en Export > Resolution, con la misma calidad por defecto). NO va en el 176; pendiente pruebas y OK para otro build.
- 27 dic (6:00 pm), PO, Voiceover: opcion B (el gancho, primeros 3 s, puede enseñar el resultado; despues su orden) y "si" a dejar correr el video seguido cuando es ambiente. Imagen de 6 pantallas enviada (Voiceover_propuesta.png); espera OK, nada programado.
- 27 dic (6:03 pm): unitarias verdes con el editor sin 1080p y el aviso de IA corregido (277, 0 fallos, 1 omitida; run 52182211157); fotos enviadas a la PO. Espera su OK para el build 177.
- 27 dic (9:13 pm), PO: opcion A, el aviso de IA va al principio (despues de entrar con Apple, una sola vez, corto, con "See details"). Imagen enviada (Aviso_de_IA_al_principio.png); espera OK, nada programado. El build 177 espera a esto.
- 27 dic (9:46 pm), PO: "ok" → aviso de IA al principio programado como en la imagen aprobada: sale una vez despues de entrar con Apple, corto, con "See details" (tambien en Profile > Privacy & Data > Cloud & AI processing). "Not now" deja entrar y se pregunta otra vez al crear. Va en el build 177 con el editor sin 1080p y el texto de IA corregido, si las pruebas salen bien.
- 27 dic (11:15 pm): build 177 enviado a TestFlight desde 3f5c6f42 (OK de la PO 9:46 pm). Unitarias run 52212114797, dos veces: 280 pruebas, 1 omitida, 1 falla en las dos: CloneRenderEndToEndTests (Split screen, codigo sin cambios) termina bien el video pero tardo 208 s y 192 s contra el limite de 180 (antes 105 y 153 s): velocidad de la Mac de GitHub. Fotos run 52212120815 iguales a la imagen aprobada.
- 27 dic (11:46 pm): BUILD 177 en TestFlight (VALID, run 52222198221, segundo intento: en el primero GitHub no tenia Macs libres). Avisado a la PO con fotos. Voiceover: falta que confirme las pantallas.
- 28 dic (9:12 am), PO, Voiceover: "no es mejor subirlos en el editor y grabar desde el editor asi van viendo... y en ese editor llevarlo al motor?" → la propuesta de 6 pantallas aparte queda reemplazada por Voiceover_en_el_editor.png: clips en orden → editor → grabadora que ya existe → "Match with Selly" → mismo editor. Falta OK; nada programado. Trabajo nuevo: abrir el editor con clips sin cortar y que el motor reciba ese proyecto y lo devuelva.
- 28 dic (9:14 am), PO: "si" a Voiceover en el editor; empieza la parte 1. Hecho en codigo, sin tocar el servidor: Tools > Voiceover (ya no dice SOON) → galeria en orden → editor con todos los clips (LocalFirst + broll_sources) → "Record your voice"; el video corre en silencio y a la par mientras graba; sonido de los clips apagado por defecto (se prende con Video sound); aviso "You need N more seconds" + "Add a clip". Pendiente: pruebas, fotos, OK para build. Parte 2 (Match with Selly) no empezada.
- 28 dic (9:46 am): Voiceover parte 1 compila; fotos (run 52313618853) revisadas y enviadas. Unitarias 52313608155: GitHub no tenia Macs; repetidas. PO pregunta por que cambiarian los botones debajo del video: es un cambio opcional, espera su decision.
- 28 dic (11:25 am): Voiceover parte 1, unitarias 52313608155: 286 pruebas, 1 omitida, 1 falla: CloneRenderEndToEndTests (Split screen, apagado en la app, codigo sin cambios) "stalled": el simulador tardo 101 s en el primer cuadro (ayer 6 s). Las 6 de Voiceover pasan. Tercera corrida seguida en que falla esa prueba (208 s, 192 s, stalled): se repite para confirmar que es la Mac. Falta: OK de la PO para el build 178; probar en iPhone grabar con el video corriendo.
- 28 dic (12:02 pm), PO: de los botones debajo del video, solo "el boton de play" → Play azul 3D; los demas quedan igual. Unitarias de Voiceover parte 1 repetidas: 286, 0 fallos (run 52313608155): lo de Split screen era la Mac lenta.
- 28 dic, Voiceover parte 2 empezada: cutsell_worker/voiceover_plan.py (reglas de la PO: orden, ambiente sin cortes, accion con su frase, gancho 3 s, nunca congelar) y 410 pruebas. Falta: que la IA mire los clips, la ruta en el servidor (rama feat/match-v1) y el boton "Match with Selly" en la app. El servidor NO se activa sin OK de la PO.
- 28 dic, Voiceover parte 2, paso 2 en codigo: cutsell_worker/voiceover_match.py (oye la voz, mira cuadros de cada clip, pregunta a Claude que es ambiente y que es accion, devuelve el corte; si la IA falla, los clips corren en orden) + 11 pruebas. No probado con videos reales ni con la IA real. ANTES de activarlo: agregar "Voiceover" al aviso de IA y a la politica (Claude vera cuadros de esos clips), ruta en el servidor, OK de la PO. Falta en la app: boton "Match with Selly" y menu del clip. Falta decidir: limpiar silencios de la voz.
- 28 dic (1:01 pm), PO: "ok" → OK al build 178 (Voiceover parte 1 + Play azul, commit 682ab19e, 286 pruebas 0 fallos) despues de revisar la foto del Play; y OK a repartir los clips de ambiente para que salgan todos. La foto salio en blanco (simulador lento): repetida.
- 28 dic (1:07 pm), PO: pregunta como integrar algo como scaledcreator.com (reposteo de TikTok a IG/FB/YouTube, link de afiliado, comentario → DM). Respuesta: el trabajo lo hace el servidor, se maneja desde Plan; nada programado.
- 28 dic (1:20 pm), PO: pidio el dibujo de "publicar en todas y mandar tu link" y revisar todo lo de Scaled Creator. Enviado Publicar_y_mandar_link.png (6 pantallas; para despues de lanzar). Hallazgos: extension de Chrome que acepta campañas de Amazon Creator Connections y lee ganancias, Trial Reels, varias palabras clave, programa de referidos 10 %. Nada programado.
- 28 dic (2:01 pm): foto del Play azul revisada (run 52355039848) y build 178 enviado a TestFlight desde 682ab19e (OK de la PO 1:01 pm). Falta VALID.
- 28 dic (2:40 pm): run del build 178 (52363864721) sin Mac libre; repetido (no se subio nada). Voiceover parte 2, app: boton "Match with Selly" (solo sale si el servidor dice voiceover_match), "Selly is matching your clips" sobre el video, y la respuesta se aplica como UN cambio (deshacer vuelve atras). Servidor: run_voiceover_job lee el proyecto guardado y no lo escribe. Falta: ruta POST /v1/voiceover/match + voiceover_match en /v1/capabilities (rama feat/match-v1), aviso de IA, menu del clip, prueba con IA real, OK de la PO.
- 28 dic (4:03 pm): **build 178 VALID** en TestFlight (run 52363864721, 4.º intento por falta de Mac). Trae Voiceover parte 1 y el Play azul. NO probado en iPhone: grabar con el video corriendo callado, y exportar con todos los clips y la voz.
- 28 dic (3:51–4:02 pm), PO: pidio el analisis completo de scaledcreator.com, requisitos y costos. Nada programado ni decidido (opciones: A lanzar primero, B incluirlo en el lanzamiento, C terminar la app y preparar Instagram; recomendada C). Requisitos encontrados: Meta = negocio verificado + App Review (hasta varias semanas). YouTube = verificacion de Google (3-5 dias habiles) + auditoria; sin ella los videos quedan privados. TikTok = web completa y app iOS YA publicada en la App Store; no aprueba apps en prueba. Amazon = links en mensajes solo si la persona acepto; no links dentro de apps que no sean "Approved Mobile Application" → preguntar a Amazon por el link que se escribe al publicar. Costo del servidor: sin calcular. Falta de la PO: negocio registrado, web y correo de contacto.
- Fotos de "Match with Selly" (run 52376609091) revisadas y enviadas. Unitarias 52369234208 repitiendose: testSeveralProductsInOnePhotoComeOutOneByOne paso de 1 minuto.
- 28 dic (4:24 pm): unitarias de eaab016d (Match with Selly, escondido): 287, 0 fallos, 1 saltada (run 52369234208, repetida). La prueba de fotos del Shop board que se paso de 1 minuto ahora tardo 4.7 s: era la Mac lenta.
- 28 dic (4:05–4:16 pm), PO: pregunta por la parte web (Scaled Creator es web) y si asi haria lo mismo. Respuesta: si, casi todo; web de CutSell con la misma cuenta; TikTok por web no exige App Store, pide redirect URI y web terminada. Orden propuesto: pagina principal con privacidad/terminos, Instagram, comentario→mensaje, Facebook/YouTube, TikTok. Ofrecido un dibujo; sin respuesta. Nada programado.
- 28 dic (4:26 pm), PO: pregunta por los otros botones debajo del video. Se entendio mal: los quiere revisar tambien (agrandar, rombo, deshacer/rehacer juntos, dibujo Botones_debajo_del_video.png). ESPERA su OK.
- 28 dic (4:29 pm), PO: en Voiceover la voz tambien puede venir de un audio extraido o de un archivo, ahi mismo. Hoy: Extract y "Music from Files" existen, pero entran como musica y no cuentan como la voz. Dibujo enviado (Voiceover_de_donde_viene_la_voz.png): "Add your voice" → Record now / From a video / Audio file; los tres entran como voz (kind voice). ESPERA OK.
- 28 dic (4:31 pm), PO: "ok" a las dos cosas. Programado: (1) Voiceover "Add your voice" → Record now / From a video / Audio file; los tres entran como voz (kind voice). El video de donde sale el audio no se agrega al proyecto. (2) Agrandar, ◇ y deshacer/rehacer (juntos) blancos con relieve. Sin build. Falta: pruebas de CI, fotos y su OK para el 179. NO probado en iPhone: sacar el audio de un video real de la galeria.
- 28 dic (5:15 pm): "Add your voice" y botones con relieve: unitarias 290, 0 fallos, 1 saltada (run 52390251421); fotos (run 52390255936) revisadas contra los dibujos y enviadas. ESPERA OK para el build 179. NO probado en iPhone: sacar el audio de un video de la galeria, escoger un archivo.
- 28 dic (5:16 pm), PO: "ok" al build 179 (Add your voice + botones con relieve). Enviado a TestFlight. Falta VALID.
- 28 dic (5:43 pm): **build 179 VALID** en TestFlight (run 52397340711). Falta que la PO lo pruebe en su iPhone.
- 28 dic (5:46 pm), PO (build 179): "si pongo el video en mute los audios añadidos no se escuchan". En el codigo el mute solo baja `video_volume` y no toca los audios; causa todavia SIN encontrar. Agregadas pruebas que miden el sonido real de la mezcla (MutedVideoSoundTests) y se le pide el reporte de Diagnostics. De paso: la barra de Voiceover no preguntaba al servidor si podia unir cuando estaba vacia (Group sin contenido no corre `.task`): corregido, sin build.
- 28 dic (6:16 pm), PO: "si ya se arreglo" (el audio con el video en mute ya se le oye; NO se cambio nada para eso en su iPhone, causa sin encontrar) y pregunta como lo envia a editar → es "Match with Selly", falta el servidor. Hecho en la rama feat/voiceover-server (9fcde6ab, NO desplegado): POST /v1/voiceover/match, trabajo en la cola, maximo 20 por hora, apagado hasta poner CUTSELL_VOICEOVER_MATCH=1; 453 pruebas pasan. App: aviso de IA y politica mencionan los clips de Voiceover. FALTA: OK para desplegar (API en Render + worker), medir costo por video con la IA real, y build 180 (el 179 casi nunca enseñaria el boton: la barra vacia no preguntaba al servidor).
- 28 dic (7:06 pm): la prueba de audio con el video en mute no termino (run 52407301630): leer fuera de linea una mezcla con el medidor (tap) se cuelga en el simulador; es la prueba, no la app. Corregida y repetida. Las otras de render que fallaron por Mac lenta ya no fallan. Sigue SIN causa confirmada.
- 28 dic (7:50 pm): pruebas 293, 0 fallos (run 52414067916). MutedVideoSoundTests pasa: con el video en mute (todo o clip por clip) el audio añadido queda en la mezcla del editor y del export; el fallo que vio la PO no se reproduce, causa sin confirmar. PO: "Sí, manda el build 180" → enviado. La pregunta de desplegar el servidor quedo SIN responder: NO desplegado (rama feat/voiceover-server local, encima de feat/simple-engine-v1, sin subir; 1 prueba vieja de fuentes falla en local, GitHub la salta).
- 28 dic (7:52 pm), PO: "Despliega el servidor de CutSell en Modal y Render y enciende Match with Selly" → DESPLEGADO (ab5d49c9 en feat/simple-engine-v1): worker Modal (run 52420418219) y API Render (dep-dcpgc7dckfvc73bn0vc0, live 8:01 pm) con CUTSELL_VOICEOVER_MATCH=1. Para apagarlo: quitar esa variable. NO probado con la IA real ni con videos reales; falta medir el costo por video.
- 28 dic (8:17 pm): **build 180 VALID** en TestFlight (run 52420229550). Falta que la PO pruebe Match with Selly; con su primer video, mirar en los logs del worker la linea "voiceover_match" (tokens in/out) para el costo.
- 28 dic (8:23 pm), PO: "revisa que hizo el video... que corto". Servidor: Match pedido 8:21:16 pm, trabajo hasta 8:21:55, y la app NO guardo ningun corte despues → el video quedo igual. Dos causas posibles, sin confirmar: (a) fallo; (b) termino pero no habia nada que cortar (clips tan largos como la voz: el plan los deja enteros) y la app igual dijo "Your clips follow your voice now". Arreglado en codigo: mensaje propio para (b). Servidor (rama local, NO desplegado): una linea de numeros con lo que hizo, en los logs privados de Render. No se leyeron los logs del worker (control de seguridad: el repo es publico).
- 28 dic (8:31 pm), PO: "si" → registro de Match with Selly desplegado en Render (bdf5b5d8, dep-dcpgqu8ae00c738l30gg, live 8:32 pm; Modal no cambio). Para verlo: logs de cutsell-api, texto "voiceover_outcome". Falta que la PO repita la prueba.
- 28 dic (9:05 pm): unitarias del mensaje nuevo: 294, 0 fallos (run 52424842559). Listo para el build 181, ESPERA OK. La PO todavia no repitio la prueba de Match with Selly.
- 29 dic (1:02 pm), PO: el build 181 y la prueba de Match quedan para despues. Ahora: (1) el flujo de Scaled Creator, (2) cortar lives, (3) hacer de los lives videos de venta para TikTok Shop. Enviados 2 dibujos (en el chat): CutSell_web.png y Live_a_videos_de_venta.png. Nada programado; ESPERA OK. Datos: hoy el limite es 10 min por video y 1 GB por archivo; un live no cabe → idea: el iPhone saca solo el sonido, el servidor escoge los momentos y se suben solo esos pedazos. TikTok guarda la grabacion 30 dias. TikTok ya tiene "LIVE Highlights" (propio).
- 29 dic (1:10 pm), PO: pide hacer el flujo de Scaled Creator "exacto como funciona" adaptado a CutSell, y los lives. Dibujos reenviados. Al dibujo de la web le falta de ellos: Trial Reel o normal, caption por red, "aplicar a todos los videos del mismo producto", horario semanal o al azar, producto reconocido solo. Recomendado: lives primero (no pide permisos de Meta/YouTube). Para ver por dentro su panel: la PO entra con su cuenta de prueba (pide tarjeta) y yo lo recorro. ESPERA respuesta.
- 29 dic (1:24 pm), PO: pregunta que skill o herramienta (Apify) puede copiar la web de Scaled Creator, y rehacerla para CutSell; mas los lives y videos de venta. Respuesta: Apify solo lee paginas publicas; el panel por dentro solo se ve entrando con una cuenta (prueba de 7 dias, pide metodo de pago). Se copia el flujo, no su diseño, textos ni marca. Dibujo nuevo con el flujo completo (6 pantallas): CutSell_web_flujo_completo.png; Live_a_videos_de_venta.png reenviado. Nada programado; ESPERA OK.
- 29 dic (1:41 pm), PO: los lives eran una idea para un servicio futuro (no tiene lives). Prefiere paquetes para AGENCIAS que manejan afiliadas: membresia por X afiliadas y X videos, mas barato por volumen. Pregunta como funcionan esas agencias. Investigado: tipos TSP / CAP / TAP; cobran retainer a la marca + % de ventas; a las creadoras les pagan por video ($30-150) + comision o por mes. Nada programado, ningun precio cambiado.
- 29 dic (1:51 pm), PO: paquetes para agencias = para despues; "vamos con selly pro". Revisado: el chat y la edicion por texto ya funcionan en el servidor en vivo; la app lo tiene con candado (`SellyPro.open` = false). Falta: probar copiar estilo con videos reales, pegar link de TikTok (no existe), plan y limite, quitar "Coming soon". Propuesto: abrirlo solo a la cuenta de la PO en el build 181. ESPERA OK.
- 29 dic (3:05 pm), PO: ya tiene cuenta en Scaled Creator (en su telefono); mando 3 capturas de la guia de inicio: 6 pasos (apagar regiones de compra, apagar 18+, pagina de Facebook, Instagram profesional, unir Facebook e Instagram, canal de YouTube opcional), barra Home / Post Settings / Editor / Schedule / Accounts. Intento de entrar en el navegador de su computadora: la entrada no quedo abierta. Nada programado.
- 29 dic (3:30 pm), PO instalo Claude en Chrome; recorrido de su cuenta de Scaled Creator SOLO mirando (sin conectar, publicar ni pagar). La guia de 6 pasos tapa las pantallas y no se paso; no se vieron por dentro: hashtags, idioma, ajustes por red, conectar cuentas, video ya cargado. Hallazgos: videos por dia por red (1-20), 2 h entre posts, productos agotados, nuevos/viejos primero, 5 versiones del mensaje con botones TikTok/Amazon/otro, ayudantes (VA) con su propio login y aprobacion, creditos (editar 3, version extra 1, publicar 1, link+mensajes 1, limpiar voz 1/min; 100 = $10), planes $0/25, $19/200, $89/1,050; hasta 4 versiones extra por video; mezcla de hooks/cuerpos/CTA; editor propio en beta iOS (TestFlight) con clon, camara por voz, batch y retakes; app propia al 91 %. Dibujo nuevo: CutSell_web_lo_que_faltaba.png (guia, reglas, mensaje, ayudantes). Nada programado; ESPERA OK.
- 29 dic (3:57-4:16 pm), PO: "avanza la guia"; se corto Chrome en el paso 1 de 6 (nada marcado ni conectado). Paso 1 (shoppable regions) = para detectar el producto etiquetado. PO DECIDE: el producto se saca desde TikTok. Investigado: la API de videos de TikTok (Display) no trae producto ni archivo; TikTok Shop Affiliate Creator API si tiene Get Showcase Products y Post Shoppable Video (publicar con el producto puesto). Caminos: A publicar en TikTok desde CutSell con el producto de su vitrina; B leer videos ya publicados con un servicio externo (costo, riesgo de permisos). Recomendado A primero. Falta confirmar requisitos de acceso. ESPERA respuesta.
- 29 dic (4:22 pm), PO: ya compro el dominio (falta saber cual y donde); pregunta como hacer toda la web con la parte tipo Scaled Creator. Plan dado: 1) pagina publica + privacidad/terminos/contacto (Render static), 2) panel con la misma cuenta de la app, 3) Instagram + comentario -> mensaje, 4) TikTok con producto de la vitrina, 5) Facebook y YouTube, 6) ayudantes, reglas, resultados. Nada programado ni gastado. ESPERA nombre del dominio y OK.
- 29 dic (4:44 pm), PO: el dominio esta en GoDaddy (falta el nombre). Dibujo de la pagina publica enviado en el chat (computadora y telefono), hecho con el logo, Selly e iconos del app: inicio, 3 pasos, 6 herramientas, publicar en todas (Coming soon), planes (hueco), preguntas, privacidad/terminos/contacto/borrar cuenta. No publicado. ESPERA OK y nombre del dominio.
- 29 dic (5:24 pm), PO: mirar tikcut.app, usecutai.com y scaledcreator.com, entender como venden y adaptarlo a CutSell con sus colores, con 3D y movimiento. Hecha una pagina de prueba PRIVADA (artifact "CutSell.ai"): telefono 3D que gira al bajar (3 pantallas), demo donde se caen silencios/errores, calculadora de horas editando, herramientas con iconos 3D, 4 redes (Coming soon), preguntas y cierre. Probada en computadora y telefono simulados. Sin testimonios ni numeros inventados. Falta: dominio exacto, precios, fotos actuales de la app, enlaces de Privacy/Terms/Contact/Delete. ESPERA OK; nada publicado en el dominio.
- 29 dic (5:47 pm), PO: no le gusta el diseno de la pagina 3D. Enviados 3 estilos distintos en imagen (solo el principio): A claro, B noche, C Selly gigante. ESPERA que escoja; no se rehace la pagina antes.
- 29 dic (6:50 pm), PO: pide otros 3 estilos. Enviados en imagen: D muro de videos, E letras grandes, F bloques (productos 3D inventados, sin marcas). ESPERA que escoja entre A y F.
- 29 dic (7:06 pm), PO: A–F no le gustan; pide mas. Enviados: G tienda 3D (telefono con toldo), H cristal (letra elegante), I stickers (amarillo), J la pagina es el editor. ESPERA respuesta.
- 29 dic (7:38 pm), PO: "tu viste las paginas que te di?". Antes solo se habia leido el texto y visto las primeras pantallas; ahora recorridas (CutAI, Scaled Creator con portada nueva: "1 video -> 20 posts", TikCut). Aprendido: fondo claro, mucho aire, titulos directos, la app funcionando, precios claros. Enviada una pagina completa en ese estilo (K limpia). ESPERA OK.
- 29 dic (8:17-8:19 pm), PO define el negocio: "somos cut.ai + scaledcreator". La web debe vender eso: del producto a la venta (escoger producto, grabar, Selly hace los videos, publicar en 4 redes, link por mensaje, ver que vende). Enviada pagina completa nueva: Pagina_del_producto_a_la_venta.png; publicar/links/resultados marcados "Coming soon". ESPERA OK.
- 29 dic (8:37 pm), PO: le gusta mas o menos el concepto, el diseno muy basico; quiere 3D como Scaled Creator, informacion clara como CutAI, robusta y comercial. Enviada version 3D completa (10 escenas 3D propias: linea de produccion, reloj, estante, calendario, etc., + tabla comparativa): CutSell_3D_parte_1 y 2. Publicar/links/resultados "Coming soon". ESPERA OK para programarla con movimiento.
- 29 dic (9:08-9:11 pm), PO: la version 3D no sirve; "esto no es de gusto: no logras venderlo, estas improvisando, no usas tools/skills, no has redactado que hacemos lo mismo que CutAI y Scaled Creator en un solo hub". Se para el diseno. Investigado (web, 29 dic): compradora = afiliada que habla a camara, 10-20 videos al dia, ingreso depende del volumen; paga CutAI $19.99/$49.99/$89.99 y Scaled $19/$89 aparte. Quejas CutAI: sin teleprompter, cortes de mas, audio desfasado. Mensaje propuesto: "You film. CutSell edits, posts and sends the link." Texto completo de la pagina enviado en el chat. Sugerido plugin Website Copywriting & Positioning. ESPERA OK del texto antes de disenar.
- 30 dic (1:59 am), PO manda grabacion de un anuncio (Nick Saraev / Skool) con 3 repos gratis: yt-dlp (bajar video), AutoClip (largo -> clips, MIT), Postiz (programar/publicar, AGPL-3.0). Leido por los subtitulos en pantalla; el audio no se pudo transcribir. Evaluacion: Postiz es util como motor para publicar en las 4 redes (igual hay que registrar apps propias y pasar aprobacion); AutoClip sirve de base para "lives -> clips"; yt-dlp no para bajar de TikTok en el producto (permisos/terminos). Ninguno cubre producto etiquetado ni link por DM. Propuesta: prueba privada de Postiz con su cuenta. ESPERA OK.
- 30 dic (2:10 am), PO: para uso comercial, publicar se programa propio (no Postiz dentro del producto); de AutoClip interesa sacar el MEJOR MOMENTO del video para crear GANCHOS (no lives). Revisado: CutSell ya transcribe y escoge tomas; Sales Mix tiene parte Hook, voiceover_match escoge gancho; no existe "3 ganchos de un video". Propuesto: funcion propia "Hooks" despues de Clean Cut (3 aperturas del mismo video, ella escoge). NUEVO, nada programado. ESPERA OK del dibujo.
- 30 dic (2:16 am), PO "ok" al dibujo de Hooks. Enviado Hooks_mejores_momentos.png (5 pantallas): boton Hooks en el editor, Selly busca, 3 ganchos con sus palabras y minuto, 3 videos con el gancho en los primeros 3 s, y caso sin gancho (frase sugerida para grabar). ESPERA OK del dibujo; nada programado.
- 30 dic (8:11 am), PO: "olvida eso" (dibujo de Hooks DESCARTADO) porque no era el sistema del video. Leido el codigo de AutoClip (zhouxiaoka/autoclip, MIT, f763640; copia solo de lectura en /home/claude/ext/autoclip). Tiene "Hook Studio" (backend/services/studio/hooks.py): parte las frases reales en trozos de 1.6-4.8 s, la IA escoge hasta 3 por ID (no inventa tiempos), los pone primero en 0:00 y luego sigue el video, + 3 textos de apertura (contrario / resultado / pregunta). Se puede usar comercialmente conservando el aviso MIT. Publica por servicios externos (Zernio, Upload-Post), no con permisos propios. Propuesta: adaptar ese modulo a CutSell. ESPERA OK; nada programado.
- 30 dic (8:18-8:22 am), PO pregunta que es MIT, AGPL y en que Postiz es igual a Scaled Creator. CORRECCION: Postiz (dic 2026) parece ya traer respuestas por palabra (comentario -> DM) en Instagram/Facebook, segun motionreel.app y el PR aavanto-postiz#3; su portada no lo menciona. No visto en Postiz: detectar videos nuevos de TikTok y republicarlos, encontrar producto/Amazon, comisiones extra. Pista: OpenReply (MIT) = motor de comentario -> DM; falta revisar. Repo publico: PO aun no decide si ponerlo privado.
- 30 dic (8:32-10:10 am), PO: pregunta si se puede publicar sin codigo de Postiz (si, con las conexiones oficiales de cada red; faltan permisos) y como se busca el producto en Amazon; pide releer Scaled Creator completo. Leidos los 100 articulos de su centro de ayuda (help.scaledcreator.com). Hallazgos: (1) sincroniza TODOS los videos de TikTok con su producto, 100 viejos por semana gratis o todos por $35, hasta 3 cuentas; no dice que lea la vitrina; (2) busca solo el producto en Amazon; si falla, se pega cualquier link de Amazon una vez y cambia todos los videos pasados y futuros de ese producto; (3) la afiliada solo da su Store ID (tag), la ayuda no pide claves ni 10 ventas; no dice como buscan; (4) revisa si esta agotado y cambia a otro listado del mismo producto; (5) sin producto de Amazon el video no se publica solo; (6) el link de TikTok del mensaje lleva al video, no al producto; (7) editor solo en Android, iPhone pronto, y el editor no publica. Oficial TikTok: API "Get Showcase Products" lista hasta 2000 productos de la vitrina (requiere permiso). Amazon Creators API: 10 ventas en 30 dias. PO afirma que cada afiliada necesita su cuenta con 10 ventas. Nada programado.
- 30 dic (11:26-12:50 pm), PO: la guia lleva todos los pasos que hagan falta; dominio = cutsell.ai (GoDaddy). Preparado en borrador, SIN publicar: Privacy, Terms, Delete your data y Contact (texto de la app + cuentas conectadas "coming soon"). Faltan correo de contacto y nombre del negocio; la politica de la app todavia muestra un correo que la PO no quiere usar: cambiarlo cuando de el nuevo. CORRECCION: TikTok no acepta una pagina sencilla ni apps en desarrollo; pide web terminada y, para iOS, app publicada en App Store (guia del 4 ago 2026). Meta pide negocio registrado, privacidad y borrado de datos. La promesa de guardar los permisos cifrados hay que cumplirla al programar.
- 30 dic (1:29 pm), PO: LLC en tramite, se llamara "CutSell.ai, LLC"; "podemos seguir montando todo". Hecho: (1) nombre puesto en el borrador de Privacy/Terms/Contact (sin publicar; no publicar como LLC hasta que exista). (2) Servidor, rama nueva feat/publish-links (0bcc9389), SIN desplegar y apagado con CUTSELL_SHARE: links por producto (Amazon con su Store ID, TikTok, propio), palabra que comentan, 5 mensajes sin repetir seguido, aviso de comision y guia de pasos; /v1/share. No publica ni manda nada todavia, no habla con ninguna red. (3) ERROR encontrado y arreglado en esa rama: al borrar la cuenta quedaban las reglas, estilos y lista de archivos de My kit en Redis. Falta desplegarlo. Pruebas: 153 bien. (4) Dibujo CutSell_web_productos_y_guia.png enviado; ESPERA OK. Falta: buscador de Amazon, publicar, permisos, correo de contacto.
- 30 dic (1:44-2:10 pm), PO: debe ser como Scaled Creator: localizar solo el producto del video de TikTok, ponerle su codigo y deep link. Hecho en feat/publish-links, SIN desplegar y apagado: comparacion de nombre, marca, tamano y modelo (seguro / preguntar / nada) y links cortos propios /l/codigo que siguen la correccion, cuentan toques y se borran con la cuenta. Falta: escoger el buscador (oficial de Amazon: 10 ventas; SerpApi 250 gratis/mes; Oxylabs $30/mes), leer el producto etiquetado de TikTok (permiso), comparar la foto, y probar en iPhone que el link abra la app de Amazon y que cuente la comision. Riesgo: la licencia de Amazon Associates no permite robots/extraccion; consultar antes de lanzar con un buscador no oficial.
- 30 dic (2:37-2:45 pm), PO: pregunta como lo hace Scaled Creator con las reglas de Amazon (no lo explican) y propone que el cliente conecte Amazon y Walmart, como con Muse. Revisado: Muse (Meta, sep 2026) es un ayudante para COMPRAR; Walmart lo acepta por su Agent Gateway desde el 23 nov, Amazon lo tiene bloqueado; no pone links de afiliada. Walmart si tiene API oficial de afiliados con busqueda y links (walmart.io, cuenta Impact); no vi minimo de ventas. Propuesto: agregar Walmart como segunda tienda y, en Amazon, que la afiliada escoja el producto una vez desde su propio telefono. Nada programado; ESPERA OK.
- 30 dic (4:15 pm), PO: el editor gratis no debe cargar nada ni usar el motor; quejas de videos lentos y 0 %. CAUSA (registros del 30 dic, build 180): cada video del editor y cada "+" subian enteros en partes de 8 MB; varios a la vez (inicio 2:51 pm, ultimos terminados 3:03 pm; dos borradores guardados 3:54 pm) y cada uno usaba un trabajo del servidor (clones/jobs, sin IA). El Export del editor ya era en el iPhone. CAMBIO en feature/shop-board (sin build): Selly Editor se queda en el iPhone (LocalEdits.swift): video, clips del "+", fotos, voces, fondo y cambios guardados en el telefono; el servidor solo recibe el nombre del proyecto. Sube solo ese video si ella usa Clean up o lo manda a Week Plan. Tambien: los espacios blancos de la linea de tiempo eran un tope de 16 fotos por clip. No cambia Voiceover (sigue subiendo para Match with Selly). PENDIENTE: los videos solo del iPhone quedan en Drafts, no en Ready; probar en iPhone.
- 30 dic (5:30 pm): pruebas de iPhone en verde (corrida 52849262088), con una nueva del camino completo sin servidor: abrir, agregar video con "+", cerrar, volver y armar el Export. Una prueba vieja inestable (boton de sonido) arreglada. SIN PROBAR: iPhone real, y la subida cuando pide Clean up o Week Plan. Build pendiente de OK de la PO.
- 30 dic (6:28 pm): build 181 en TestFlight (VALID) con OK de la PO: editor free en el iPhone + mensaje de Match with Selly sin cortes. Falta su prueba en el iPhone.
- 31 dic (1 pm), PO: "como es que se hara lo de amazon busca la solucion". SOLUCION PROPUESTA (falta OK): buscar el producto con el buscador web de la API de Claude limitado a amazon.com (proveedor que ya usamos; 10 USD por 1,000 busquedas + lectura), guardar solo el codigo del producto (ASIN) y armar el link directo amazon.com/dp/ASIN?tag=ID de la afiliada. No pide 10 ventas ni llave. PRUEBA (busqueda manual, no el servicio): 6 productos reales, los 6 aparecieron; comparador: 2 seguros y correctos, 4 preguntan. Antes daba seguro uno equivocado (Tarte shimmer): corregido con prueba en feat/publish-links (sin desplegar).
- CORRECCION al plan del 30 dic (llave de Amazon de cada afiliada con 10+ ventas): las reglas de Amazon (IP License 2(b)) dicen que la llave es personal y no se puede dar a otros, y que no se usa el codigo de otra persona. Descartado. Brave Search: sus terminos prohiben guardar resultados. Links: Amazon exige que se vea que va a Amazon; revisar el link corto /l/ antes de usarlo con Amazon (mejor link directo). SIN CONFIRMAR: permiso de TikTok para leer el producto de videos viejos; comision real en iPhone.
- 31 dic: video de Scaled Creator sobre Creator Connections: es comision extra que la creadora acepta en Amazon; no conecta cuentas ni busca productos. Idea propuesta: boton "Ver si hay comision extra" (sin OK).
- 31 dic (4 pm), PO envio 8 fotos de Scaled Creator (solo en el chat). LO QUE MUESTRAN: TikTok pide solo permisos normales (perfil, estadisticas, videos publicos: user.info.*, video.list), sin TikTok Shop ni publicar. De Amazon pide solo el ID (yourtag-20), sin llave ni clave. Avisa que hay que poner en Amazon las redes y scaledcreator.com porque sus links pasan por su web. Tiene extension de Chrome (solo computadora) que lee ganancias y busca comisiones extra. La lista de datos de video de TikTok (doc oficial) no trae el producto: como lo sacan sigue SIN CONFIRMAR.
- CAMBIO en feat/publish-links (sin desplegar): el link de Amazon va directo a amazon.com con el ID de ella (Commission Statement 2(e): un link que pasa solo por otra web pierde la comision). Consecuencia: CutSell no cuenta los clics de Amazon. Guia: paso nuevo "List your social accounts on Amazon". 44 pruebas en verde.
- 31 dic (4:10 pm), PO: "no hiciste un scrap en toda la pagina?". Recorrida su cuenta de Scaled Creator (solo mirar; nada guardado). HALLAZGOS: (1) ya tienen app de iPhone y Android que edita: auto edit, hasta 4 versiones extra, Mix & Match de hook/body/CTA, limpieza de voz, y publica en 4 redes: compite de frente con CutSell. (2) Precios por creditos: gratis 25/mes; Starter 19 USD (200); Pro desde 89 (1,050); 100 creditos 10 USD. Editar 3, version 1, publicar en 4 redes 1, link + DM 1. (3) Sus 10 videos: "Product Details Unavailable", 0 con producto; el match depende del producto del video. Sin match, se pega la URL de Amazon a mano. (4) Extension: busca Y ACEPTA comisiones extra. (5) Auto Post de su cuenta: OFF. (6) No dicen como buscan en Amazon (privacidad y terminos leidos). (7) Desde el 30 dic entrenan su IA con lo que se edita, se puede apagar.
- 31 dic (4:20 pm), PO no tiene videos con producto de TikTok Shop. Segunda prueba (a mano, sin costo): 6 productos mas (Wavytalk, Dr.Melaxin, Comfrt, Micro Ingredients, Made By Mitchell, Halara). Total 12: marca encontrada en 12; comparador 4 seguros y ninguno equivocado, 8 pregunta; en Halara no salio el modelo exacto. CORRECCION: el buscador da nombre y link, NO foto; "3 opciones con foto" no se puede asi. Imagen enviada (3 pantallas: segura / cual es / no es ninguno), espera OK. Nada programado.
- 31 dic (4:35 pm), PO: "se supone que esta parte se hara primero en la web". La publicacion y los productos de Amazon van PRIMERO EN LA WEB; la app despues. La imagen de la app no se usa. Imagen web enviada (3 pantallas: Your products / Which one is it? / Find it on Amazon), espera OK. En la web, si no se encuentra, se pega el link. Nada programado.
