import os
import unicodedata
import numpy as np
import speech_recognition as sr
import tensorflow as tf
from keras.applications.mobilenet_v2 import (
    MobileNetV2,
    decode_predictions,
    preprocess_input,
)
from keras.preprocessing import image

print("Cargando modelo de Inteligencia Artificial (MobileNetV2)...")
# Aquí se carga el modelo neuronal preentrenado MobileNetV2 con los pesos de ImageNet
modelo = MobileNetV2(weights="imagenet")
print("Modelo cargado correctamente.")


def normalizar_texto(texto: str) -> str:
    """Convierte el texto a minúsculas y elimina tildes para comparar comandos hablados."""
    texto = texto.lower().strip()
    texto_sin_tildes = "".join(
        c for c in unicodedata.normalize("NFD", texto)
        if unicodedata.category(c) != "Mn"
    )
    return texto_sin_tildes


# RECONOCIMIENTO DE VOZ
def reconocer_voz(repetir: bool = False) -> str | None:
    reconocedor = sr.Recognizer()

    while True:
        texto = None
        try:
            with sr.Microphone() as fuente:
                print("\nAjustando el micrófono al ruido ambiente...")
                reconocedor.adjust_for_ambient_noise(fuente, duration=1)
                print("Habla ahora...")
                audio = reconocedor.listen(fuente, timeout=8, phrase_time_limit=8)

            texto = reconocedor.recognize_google(audio, language="es-MX")
            print("\nLa Inteligencia Artificial reconoció:")
            print(texto)

        except sr.UnknownValueError:
            print("No se pudo comprender el audio.")
        except sr.RequestError:
            print("Error de conexión con el servicio de voz.")
        except sr.WaitTimeoutError:
            print("No se detectó voz a tiempo.")
        except OSError as error:
            print("Revisa el micrófono:", error)
            return None

        if not repetir:
            return texto

        respuesta = input("\n¿Deseas repetir el reconocimiento de voz? (s/n): ").strip().lower()
        if respuesta != "s":
            return texto


# RECONOCIMIENTO DE IMAGENES
def reconocer_imagen() -> None:
    ruta = input("\nEscribe la ruta de la imagen (o arrástrala aquí): ").strip().strip('"').strip("'")

    if not os.path.exists(ruta):
        print("No se encontró la imagen.")
        return

    try:
        img = image.load_img(ruta, target_size=(224, 224))
        arreglo = image.img_to_array(img)
        arreglo = np.expand_dims(arreglo, axis=0)
        arreglo = preprocess_input(arreglo)

        predicciones = modelo.predict(arreglo, verbose=0)
        resultados = decode_predictions(predicciones, top=3)[0]

        print("\nRESULTADOS DEL ANÁLISIS:")
        for identificador, nombre, probabilidad in resultados:
            print(f"{nombre} - Confianza: {round(float(probabilidad) * 100, 2)} %")
    except Exception as error:
        print("No fue posible analizar la imagen:", error)


# RETO ADICIONAL: COMANDOS POR VOZ
def ejecutar_comando_por_voz() -> bool:
    """
    Escucha una instrucción hablada y ejecuta la función correspondiente.
    Devuelve False si el usuario pide salir del programa, o True para seguir en el menú.
    """
    print("\n--- MODO COMANDO POR VOZ ---")
    print('Di: "Quiero reconocer una imagen", "Quiero reconocer mi voz" o "Salir del programa".')
    instruccion = reconocer_voz(repetir=False)

    if not instruccion:
        print("No se recibió una instrucción válida.")
        return True

    comando = normalizar_texto(instruccion)

    if "salir del programa" in comando or comando == "salir":
        print("Comando detectado: Salir del programa.")
        print("Gracias por utilizar el asistente.")
        return False
    elif "reconocer una imagen" in comando or "reconocer imagen" in comando:
        print("Comando detectado: Reconocer imagen.")
        reconocer_imagen()
    elif "reconocer mi voz" in comando or "reconocer voz" in comando:
        print("Comando detectado: Reconocer voz.")
        reconocer_voz(repetir=False)
    else:
        print(f'No se reconoció un comando asociado a: "{instruccion}".')

    return True


# MENU PRINCIPAL
def menu() -> None:
    while True:
        print("\n===============================")
        print(" ASISTENTE DE INTELIGENCIA ARTIFICIAL")
        print("===============================")
        print("1. Reconocer voz")
        print("2. Reconocer imagen")
        print("3. Repetir reconocimiento de voz")
        print("4. Dar instrucción por voz (Reto)")
        print("5. Salir")

        opcion = input("Selecciona una opción: ").strip()

        if opcion == "1":
            reconocer_voz(repetir=False)
        elif opcion == "2":
            reconocer_imagen()
        elif opcion == "3":
            reconocer_voz(repetir=True)
        elif opcion == "4":
            continuar = ejecutar_comando_por_voz()
            if not continuar:
                break
        elif opcion == "5":
            print("Gracias por utilizar el asistente.")
            break
        else:
            print("Opción no válida.")


if __name__ == "__main__":
    menu()