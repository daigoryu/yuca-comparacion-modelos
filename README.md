# Comparación experimental de modelos preentrenados para reconocer enfermedades de la yuca

Trabajo de *Aprendizaje Computacional* (Ingeniería de Sistemas, Universidad de Córdoba). Profesor: Oswaldo Vélez Langs, PhD.

**Pregunta de investigación:** ¿qué arquitectura de red neuronal preentrenada ofrece el mejor equilibrio entre desempeño por clase, generalización y costo computacional para clasificar enfermedades de la yuca, bajo un protocolo experimental común?

Las etiquetas son categorías de referencia para un ejercicio académico; **no** constituyen un diagnóstico agronómico.

## Datos

- Fuente: TensorFlow Datasets, `cassava` (iCassava 2019), versión 0.1.0.
- 5 clases: `cbb`, `cbsd`, `cgm`, `cmd`, `healthy`.
- Particiones oficiales de TFDS, sin modificar: 5.656 entrenamiento, 1.889 validación y 1.885 prueba.
- Imágenes redimensionadas a 224×224. Sin augmentation en validación ni prueba.

## Experimentos

| Nombre de archivo | Descripción |
|---|---|
| `e0_mayoritaria`, `e0_cnn_pequena` | Baselines (clase mayoritaria y CNN pequeña) |
| `e1_mobilenetv2` | Extracción de características: MobileNetV2 congelada, cabeza entrenable |
| `e2_finetuning_mobilenetv2` | Fine-tuning parcial desde E1: se descongelan `block_16`, `Conv_1` y `out_relu` (sin BatchNorm) |
| `e3_resnet50` | Extracción de características con ResNet50 (mismo protocolo que E1) |
| `extra_aug_e1_mobilenetv2` | E1 con augmentation moderado solo en entrenamiento |

Las repeticiones con otras semillas terminan en `_s43` y `_s44`. Comparación primaria: E1 vs E3. Secundaria: E1 vs E2.

## Configuración común

- Semilla 42, imágenes 224×224, batch 32.
- Presupuesto: E0 hasta 15 épocas (lr 1e-3); E1, E3 y extra hasta 10 épocas (Adam, lr 1e-3); E2 hasta 10 épocas (Adam, lr 1e-5).
- `EarlyStopping` sobre `val_loss`, paciencia 3, restaurando los mejores pesos.
- Sin pesos de clase. Métrica principal: macro-F1.
- El conjunto de prueba se evalúa una vez por experimento final y no se usa para decidir hiperparámetros.

## Cómo ejecutar

1. Abrir los notebooks en Google Colab con GPU (Entorno de ejecución → Cambiar tipo → GPU T4).
2. Crear en Google Drive una carpeta `yuca` (en minúscula) con las subcarpetas `resultados`, `modelos`, `figuras`, `texto` y `codigo`.
3. En la primera celda de cada notebook, instalar dependencias si hace falta (`pip install -r requirements.txt`; en Colab basta con `pip install importlib_resources`) y ejecutar el bloque común, que monta Drive, descarga `cassava` y define las funciones de construcción, entrenamiento y evaluación. Debe imprimir 5 clases y tamaños 5656 / 1889 / 1885.
4. Ejecutar los notebooks en orden:
   - `01_datos_eda.ipynb`: inventario, EDA y duplicados.
   - `02_e0_baseline.ipynb`: E0.
   - `03_e1_e3.ipynb`: E1 y E3, con semillas 42, 43 y 44 donde corresponda.
   - `04_e2_extra_errores.ipynb`: E2, experimento extra, errores, Grad-CAM y tabla consolidada.
5. E2 requiere `modelos/e1_mobilenetv2.weights.h5`, generado por E1.

## Estructura

```
.
├── 01_datos_eda.ipynb
├── 02_e0_baseline.ipynb
├── 03_e1_e3.ipynb
├── 04_e2_extra_errores.ipynb
├── comparar_e1_e3.py
├── requirements.txt
├── resultados/    JSON por experimento y tabla_consolidada.csv
├── figuras/       curvas, errores.png, gradcam.png, gráficos comparativos
└── texto/         borradores del informe
```

## Pesos

Los pesos (`*.weights.h5`) no están en el repositorio por tamaño: https://drive.google.com/drive/folders/1njkA3UAVcpnO6GAHFXXl_lqOeJOVMbj0?usp=sharing

## Resultados en prueba (conjunto de 1.885 imágenes)

Ver `resultados/tabla_consolidada.csv`. Los tiempos de entrenamiento e inferencia provienen de sesiones distintas de Colab y no son comparables entre experimentos.

## Limitaciones

Una sola partición, pocas semillas, sin identificadores de planta o finca, sin ajuste de hiperparámetros, desbalance de clases sin corregir y datos de Uganda que no garantizan desempeño en cultivos colombianos. Detalle en el informe.

## Integrantes

- Samuel Failach (datos, EDA, protocolo y E0)
- Juan David Andrade Llanos (E1 y E3)
- Obando Gomez (E2, experimento extra, errores, Grad-CAM, consolidación, repositorio e informe)
