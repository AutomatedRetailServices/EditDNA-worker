# Flujo v6 para crear un video (PO, 23 dic 2026: "ok perfecto podemos ir implementando ese workflow")

New video → What are you promoting? → cámara o galería → **Your video** → **Selly is cutting your video** → el editor se abre solo.

- Quitadas de este flujo: Before you record, Choose your style, Ready to edit, la galería de 2 pasos, Your cut is ready.
- Una sola galería (uno, varios o B-roll); el B-roll se marca en el mismo video; con B-roll también salen fotos.
- Your video: fondo del editor, clips en secuencia, Product, B-roll (orden, ×, bocina, Keep this order), Overlap audio, Auto Zoom.
- Código: `YourVideoView.swift`, `SellyCuttingView` (ProcessingScreen.swift), `GalleryPickerView` (`onCreateVideo`), `CreateFlowView`, `CreateCameraView`. Pruebas: `FlowV6Tests.swift`.
- La fila "B-roll · N ›" (hoja con todas las tomas) es nueva; el resto existía.
- El fondo de la pantalla de Selly es el del propio video de Selly (azul a blanco); no es idéntico a la cúpula del fondo Dot.
- Bulk (videos separados) queda solo en Plan y todavía usa Choose your style.

Pendiente de aprobar: un solo diseño para las pantallas de error; conectar Split, Green screen, Sales Mix, Shop board y Plan directo, sin pasar por otro Home.
