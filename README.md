# Área quemada en El Arenal (Ávila, 2025) con una CNN y Sentinel-2

Proyecto final de Aprendizaje Automático - Antonio Isabel García - Grado en Ingeniería Matemática, Universidad Francisco de Vitoria

Una red convolucional aprende a distinguir píxeles quemados y no quemados a partir de dos imágenes
Sentinel-2 (antes y después del incendio de julio de 2025) y del perímetro oficial de Copernicus EMS.
La imagen se divide en dos zonas que no se tocan: la red se entrena en la oeste y se evalúa en la este.
Se compara con el método clásico, un umbral sobre el índice dNBR.

## Requisitos

- MATLAB R2024a o posterior
- Deep Learning Toolbox (es la única toolbox necesaria)

## Ficheros

| Fichero | Qué es |
|---|---|
| `Incendios.m` | Script principal: datos, análisis exploratorio, baseline dNBR, parches, red y prueba |
| `cargar_incendio.m` | Lee las imágenes y el polígono y devuelve el recorte del incendio |
| `datos.mat` | Recorte ya preparado (20 bandas, máscara de nubes y etiqueta) |
| `datos/elarenal/EMSR826_observedEventA.json` | Perímetro quemado de Copernicus EMS |

## Ejecución rápida (con `datos.mat`)

Abrir MATLAB en esta carpeta y ejecutar:

```matlab
Incendios
```

Al encontrar `datos.mat`, el script no necesita las imágenes de satélite. Tarda unos minutos (casi todo es
el entrenamiento). Las cifras quedan en `resultados.txt` y las figuras en `figuras/`.

## Reproducir desde cero (sin `datos.mat`)

1. Descargar de [Copernicus Browser](https://browser.dataspace.copernicus.eu) (cuenta gratuita) los dos
   productos Sentinel-2 L2A y descomprimirlos:
   - Antes: `S2B_MSIL2A_20250724T110619_N0511_R137_T30TUK_20250724T133722`
   - Después: `S2C_MSIL2A_20250808T110641_N0511_R137_T30TUK_20250808T144618`
2. Cambiar en `Incendios.m` (líneas 13–16) la carpeta `img` por donde estén las dos carpetas `.SAFE`.
3. Borrar `datos.mat` y ejecutar `Incendios`. La primera vez tarda 10–20 minutos en leer las imágenes.

El polígono procede de la activación
[EMSR826](https://mapping.emergency.copernicus.eu/activations/EMSR826) de Copernicus EMS
(AOI01, producto *Grading*, versión 1, capa `observedEventA`).

## Fuentes

- Imágenes: Copernicus Sentinel-2 L2A (ESA), licencia de datos Sentinel.
- Perímetro: Copernicus Emergency Management Service, EMSR826. Uso libre citando la fuente.
