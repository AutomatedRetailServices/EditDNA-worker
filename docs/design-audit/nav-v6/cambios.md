# Nav v6 · degradado como ChatGPT, medido (14 dic)

Figma 3269:2 (Home) y 3269:134 (Selly); reemplazan v5 (3267:2/133, «YA NO SE USA»). APROBADO (PO «sí», 14 dic).

Medido en la captura de ChatGPT de la PO (1206×2622): azul = 1 − smoothstep(0.985, 1.46, d),
d = distancia elíptica desde (50 % ancho, −44 % alto) con radios 0.878 ancho × 0.85 alto. Error medio 2 %.

| | Figma | App |
|---|---|---|
| Fondo | rectángulo blanco + rectángulo con radial #1B46FA (paradas = domeEdge) | `Color.white` + `EllipticalGradient(domeStops)` del mismo tamaño y centro |
| Antes | lineal #1B46FA→blanco + brillo elíptico (se aclaraba antes y el brillo dejaba una curva) | igual (build 149) |
