# App Android: instalación y compatibilidad

App nativa en Kotlin que ejecuta el motor Python `artificial_neuron` mediante [Chaquopy](https://chaquo.com/chaquopy/).

## Estado de la verificación

| Qué | Estado |
| --- | --- |
| Compilación del APK de depuración (GitHub Actions) | Verificado |
| Motor dentro del APK idéntico byte a byte al del repositorio | Verificado en cada compilación |
| Sin permiso `INTERNET` | Verificado en cada compilación |
| Emulador x86_64 sin red: Android 9 (API 28), 13 (API 33) y 16 (API 36) | Verificado |
| **Bliss OS (en una máquina real o virtual)** | **No verificado** |
| Dispositivo ARM64 | No verificado (las bibliotecas se incluyen, pero no se han ejecutado) |
| Aspecto visual de la interfaz (incluido el diseño de dos columnas) | No revisado |
| Ratón, teclado físico y ventanas redimensionables de escritorio | No verificado |

El emulador oficial de Android no es Bliss OS: Bliss tiene su propio kernel, controladores y cambios de escritorio.

## Compatibilidad

| Componente | Versión |
| --- | --- |
| Chaquopy | 17.2.0 |
| Python en la app | 3.11 |
| Android Gradle Plugin / Gradle | 8.13.2 / 8.13 |
| Kotlin | 2.2.21 |
| Android mínimo / objetivo | 7.0 (API 24) / API 34 |
| Arquitecturas | `x86_64`, `arm64-v8a` |

- Chaquopy 17 requiere Android 7.0 (API 24) o posterior.
- El ABI `x86_64` de Android presupone una CPU **x86-64-v2** (con SSE4.2 y POPCNT).
- No se usan paquetes de `pip`, APIs externas ni modelos.

## Descargar el APK

1. Abre la pestaña **Actions** del repositorio, workflow **Android APK**.
2. Entra en la última ejecución correcta de la rama `android-app`.
3. En **Artifacts**, descarga `ArtificialNeuron-apk` (hay que iniciar sesión en GitHub).
4. Descomprime el ZIP: contiene `ArtificialNeuron-debug.apk` y su SHA-256.

GitHub borra los artefactos pasado el plazo de retención (90 días por defecto).

## Instalar en Bliss OS

**Desde Bliss OS**

1. Comprueba la versión en *Ajustes → Información del teléfono/tablet*.
2. Copia o descarga el APK y ábrelo con el gestor de archivos.
3. Si lo pide, permite *Instalar aplicaciones desconocidas* para esa app.
4. Pulsa **Instalar** y abre **ArtificialNeuron**.

**Por ADB desde otro equipo** (activa las opciones de desarrollador y la depuración):

```bash
adb connect IP_DE_BLISS:5555
adb install ArtificialNeuron-debug.apk
```

Cada compilación de CI usa una clave de depuración distinta. Para actualizar, desinstala antes la versión anterior (`adb uninstall io.github.jackson33bo.artificialneuron`).

## Uso

- **Entrada:** escribe tantos números como entradas tenga la neurona (`1, 0`) y pulsa *Procesar*. Usa punto decimal. El motor solo admite números, no texto.
- **Memoria interna:** una barra por entrada.
- **Entrenamiento:** un ejemplo por línea (`0, 1 -> 1`). Al terminar, la memoria queda vacía.
- **Reiniciar memoria** conserva lo aprendido; **Reiniciar todo** borra pesos e historial.
- El historial, los pesos y la memoria viven en RAM: se pierden si Android cierra la app.

## Prueba manual pendiente en Bliss OS

1. Instalar y abrir con la red desconectada.
2. Procesar `1, 0`: la salida es 0.5000 y `m1` es 0.500.
3. Entrenar con el ejemplo OR: el error baja de 0.2500 a menos de 0.01.
4. Redimensionar la ventana: se conservan pesos e historial.
5. Probar ratón y tecla Intro.

Si falla, guarda `adb logcat -d > logcat.txt` y anota la versión de Bliss OS.

## Compilar en local

Necesitas JDK 17, el SDK de Android (plataforma 35) y Python 3.11.

```bash
cd android
./gradlew assembleDebug
# APK: android/app/build/outputs/apk/debug/app-debug.apk
```

## Arquitectura

```text
artificial_neuron/                    motor (sin cambios), copiado al compilar
android/app/src/main/python/          neuron_bridge.py: texto, historial y JSON
android/app/src/main/java/.../        MainActivity.kt y Charts.kt: interfaz
```

## Pruebas

- `python -m unittest -v`: motor y puente, sin Android (30 pruebas).
- `MainActivityTest`: 3 pruebas de interfaz en emulador (procesar y reiniciar, entrenar y recrear la pantalla, entrada no válida).
