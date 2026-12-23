> **22 dic: DESCARTADO como mapa por la PO.** Se parte de las pantallas reales del build 162 (ver BITACORA).

# App simple v1 (propuesta, 22 dic 2026, ESPERA OK de la PO)

Figma `rXfUuJQgwZIZJTuONvU1Z7`, frame `3320:213`. Nada de esto está en el app.

8 pantallas: Home · Grabar o subir · Ready to edit · Videos · Tu video · Editor · Plan · Perfil. Barra: Home · Videos · Plan.

- Home + pestaña Selly → Home con «Ask Selly».
- All tools → se quita; cada función en un solo lugar.
- Clean cut / B-roll / Green screen → una cámara con 3 modos.
- Single / Bulk / Combine → una pregunta solo cuando hay varios videos.
- Ready to edit + Choose your style → una pantalla. Processing → avance en Videos. Ready + Export + Saved + Add to Plan → Tu video.
- Sales mix, Split screen, Duplícate → se piden a Selly (PRO). My kit, Shop board → Perfil.

La imagen de Selly en Figma es un espacio marcado (la red no dejó subirla).

## v2 (22 dic, PO: «falta el botón de menú… como ChatGPT»)
Botón de menú arriba a la izquierda en Home → menú lateral (Figma `3321:234`) con todas las funciones una por una: Clean cut, B-roll, Green screen, Split screen, Sales mix, Duplicate me, Selly Editor, Shop board, My kit; Perfil abajo. El ícono de Perfil sale de Home; My kit y Shop board salen de Perfil. Voiceover queda solo dentro del editor.

## v3 (22 dic, PO: «como lo tenemos ahora en el app el menú… el botón»)
Se descarta el menú de lado (marcado YA NO SE USA). Vuelve el botón de los 4 puntitos en la barra (Home · Videos · Plan · Tools) y su pantalla actual de tarjetas (clon de `3274:2` → `3322:229`). Perfil vuelve arriba a la derecha en Home.

## Cada tool, paso a paso (22 dic, PO: «¿cómo funciona cada tool cuando se abre?»)
Figma `3323:500`. 10 filas con clones de pantallas ya hechas (Green screen v3, Split screen, Sales Mix v6/v7, Shop board, My kit) y las de App simple. Pantallas nuevas: Voiceover claro (2). Sales Mix pasa de morado a azul; el selector de la semana va sin Single / Bulk / Combine.

## Plantillas · todos los pasos (22 dic, PO: «dame las plantillas de cada paso»)
Figma `3325:278` (reemplaza `3323:500`): 49 pasos en 10 filas. Pantallas nuevas: «You picked 2 videos» (uno / uno por cada uno), Ready to edit sin B-roll, Style, Post or save, Putting your parts together, cambiar día y hora, My rules. El resto son clones de diseños previos en azul.

## New video · tarjetas con movimiento (22 dic, PO: «un opcional dinámico… así está muy feo y aburrido»)
Se quitan Single / Bulk / Combine y la pregunta «¿uno o varios?» (OK de la PO: Clean Cut y B-roll dan siempre un solo video; varios videos = Batch and Plan, con «Sin fecha»). Al tocar New video sale una hoja con 3 tarjetas animadas: One clip · Many clips · B-roll (nombre pedido por la PO). Diseño propio (no las dos tarjetas de CutAI). Espera OK.

### v4 de esa hoja (22 dic, PO: «no me gustan los iconos ni el formato, está horrible»)
Tarjetas con íconos: descartadas. Nuevo formato: 3 tarjetas altas (One clip, Many clips, B-roll) con Selly en 3D recortada de sus clips actuales (ready, wave / joy / cart jump, selfie); la activa se ensancha y muestra su frase, las otras dos quedan delgadas; un toque en cualquiera la abre. Sin costo (no se generó nada). Imagen no subida a Figma (la red bloquea la subida). Espera OK.

### v5 (22 dic, PO sobre la v4: «eso está PEOR»)
v4 descartada. Tres formatos simples con dibujos 3D propios hechos en Blender, sin costo (claqueta, tira de película, bolsa con video): A = 2 tarjetas + B-roll ancha; B = 3 iguales; C = lista. Espera que la PO escoja. Sin subir a Figma.

### New video: APROBADA la B (22 dic, PO: «amo el b») · Home con el mismo estilo, 3 opciones
B = tres tarjetas iguales con dibujos 3D propios (claqueta, tira, bolsa). Movimiento pendiente. Home (PO: «con ese estilo… el formato de TikCut»): 1 = Start + Record / Upload + caja «Making · Change»; 2 = las 3 tarjetas de la B dentro de Home (sin hoja) + Edit it myself / Ask Selly; 3 = botón grande New video + 2 tarjetas, fondo degradado. Espera que la PO escoja.

### Home: APROBADA la 3 (22 dic, PO: «me gusta el 3 y cuando se le da a New video sale el menú que elegimos»)
Home 3 (degradado, Selly, botón New video, Edit it myself, Ask Selly PRO, barra Home · Videos · Plan · Tools) → New video abre la hoja B → la tarjeta abre la cámara. Muestra animada hecha (Selly saluda, claqueta golpea, los 3 videos saltan, la bolsa se mece). Falta el OK para construir. Fuentes de los dibujos: Blender, propias, sin costo.
- 22 dic, PO: en la Home 3 el PRIMER video de Selly es el de esconderse a un lado y otro (03_enter); después saluda. La sombra va aparte y sigue a Selly; al asomarse, el cuerpo queda detrás del panel blanco.
- 22 dic, PO: orden de la entrada de Selly: NO empieza caminando en el centro. Se asoma derecha → izquierda, 2 veces, y luego entra con el carrito y saluda (cuadros a 15 fps de 03_enter: 37–107, 37–107, 120–180). Reemplaza el orden anterior.

### Todas las pantallas en el estilo de la Home (22 dic, PO: «faltan las demás plantillas, verlas bien… y ver el diseño y conectividad»)
53 pantallas en 12 caminos, conectadas entre sí (prototipo para tocar + 12 láminas con flechas; enviados a la PO, no están en el repo). Encabezado azul con dibujo 3D propio, panel blanco redondeado, un botón azul grande abajo.
Cambios PROPUESTOS (esperan OK): Tools con 8 tarjetas (Edits ya es «Videos» en la barra; Voiceover vive en el editor); Sales Mix en 5 pasos (era 7); Green screen con una sola pregunta final («Save as B-roll» dentro de Post or save); el producto se escoge en Ready to edit, no antes de grabar; las 4 herramientas nuevas del kit visual hechas en Blender, sin costo. Persona y productos son dibujos de muestra. No subido a Figma (la red bloquea las imágenes).

### Compacto: 16 pantallas (22 dic, PO: «revisa muy bien todo el esquema» + «reduce lo repetitivo y llévalo a un diseño compacto y clean»)
Reemplaza la versión de 53 pantallas. Regla: cada cosa existe una sola vez. 1 Home · 2 New video · 3 Cámara (Talk, B-roll, Green screen, Split) · 4 Tus videos (un solo selector) · 5 Ready to edit (igual para un clip, varios y B-roll) · 6 Videos (el avance va dentro de su cuadro) · 7 Tu video · 8 Post or save · 9 Editor · 10 Ask Selly · 11 Plan · 12 Día y hora · 13 Tools (4: Green screen, Split screen, Sales Mix, Shop board) · 14 Sales Mix · 15 Shop board · 16 Perfil + My kit.
Movido, no borrado: guion, auto-pausa, flash, cuadrícula, espejo y duración máxima → los 3 puntitos de la cámara; Clean Cut y B-roll → New video; Batch and Plan → Plan; My kit → Perfil; Voiceover → Editor · Audio; botón Edit del editor → los botones salen al tocar un pedazo. Quedan como hoy: bienvenida, entrar con Apple, permisos, borrar un video. ESPERA OK. Prototipo y láminas enviados a la PO, no están en el repo.
