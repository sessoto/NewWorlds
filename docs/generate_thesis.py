"""
Genera un documento Word tipo tesis universitaria con el estado del proyecto
NewWorlds (detección de exoplanetas en curvas de luz de Kepler).

Uso:
    python docs/generate_thesis.py

Salida:
    docs/tesis_newworlds.docx
"""

import os
from datetime import date
from docx import Document
from docx.shared import Pt, Cm, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


OUT_PATH = os.path.join(os.path.dirname(__file__), "tesis_newworlds.docx")


def set_cell_border(cell, **kwargs):
    """Helper para bordes de tabla (no usado actualmente)."""
    pass


def add_page_number(paragraph):
    """Agrega un campo de número de página al párrafo dado."""
    run = paragraph.add_run()
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "end")
    run._element.append(fldChar1)
    run._element.append(instrText)
    run._element.append(fldChar2)


def setup_document():
    doc = Document()

    # Márgenes
    for section in doc.sections:
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(3.0)
        section.right_margin = Cm(2.5)

    # Estilo Normal: fuente
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15

    # Estilo de código
    if "CodeBlock" not in [s.name for s in doc.styles]:
        code_style = doc.styles.add_style("CodeBlock", WD_STYLE_TYPE.PARAGRAPH)
        code_style.font.name = "Consolas"
        code_style.font.size = Pt(9)
        code_style.paragraph_format.left_indent = Cm(1)
        code_style.paragraph_format.space_before = Pt(4)
        code_style.paragraph_format.space_after = Pt(4)

    # Footer con número de página
    section = doc.sections[0]
    footer = section.footer
    footer_para = footer.paragraphs[0]
    footer_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number(footer_para)

    return doc


def add_title_page(doc):
    """Portada formal."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(120)
    r = p.add_run("NewWorlds")
    r.bold = True
    r.font.size = Pt(28)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Detección de exoplanetas en tránsito mediante aprendizaje profundo "
                  "sobre curvas de luz de Kepler y TESS")
    r.italic = True
    r.font.size = Pt(14)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(60)
    r = p.add_run("Documento técnico del proyecto")
    r.font.size = Pt(12)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(200)
    r = p.add_run("Matías\n")
    r.font.size = Pt(14)
    r.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
              "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
    hoy = date.today()
    r = p.add_run(f"{hoy.day} de {_MESES[hoy.month - 1]} de {hoy.year}")
    r.font.size = Pt(11)

    doc.add_page_break()


def heading(doc, text, level=1):
    """Agrega un encabezado y aplica numeración manual implícita en el texto."""
    h = doc.add_heading(text, level=level)
    if level == 1:
        for run in h.runs:
            run.font.size = Pt(18)
        # nueva página antes de cada capítulo (excepto el primero)
    elif level == 2:
        for run in h.runs:
            run.font.size = Pt(14)
    elif level == 3:
        for run in h.runs:
            run.font.size = Pt(12)
    return h


def chapter(doc, text):
    """Encabezado de capítulo con salto de página previo."""
    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)
    return heading(doc, text, level=1)


def para(doc, text, justify=True):
    p = doc.add_paragraph(text)
    if justify:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def bullets(doc, items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def numbered(doc, items):
    for it in items:
        doc.add_paragraph(it, style="List Number")


def code(doc, text):
    p = doc.add_paragraph(text, style="CodeBlock")
    return p


def bold_run(p, text):
    r = p.add_run(text)
    r.bold = True
    return r


# ============================================================================
# CONTENIDO DEL DOCUMENTO
# ============================================================================

def write_resumen(doc):
    heading(doc, "Resumen", level=1)
    para(doc,
        "Este documento describe el proyecto NewWorlds, un sistema de detección "
        "automática de exoplanetas en curvas de luz fotométricas mediante una red "
        "neuronal convolucional-recurrente (Conv1D + BiLSTM). El sistema procesa "
        "datos de la misión Kepler de la NASA, aprende a distinguir tránsitos "
        "planetarios reales de falsos positivos (variables eclipsantes, ruido "
        "instrumental y sistemáticas), y se aplica también a datos de la misión "
        "TESS para descubrir candidatos en estrellas no caracterizadas previamente.")
    para(doc,
        "El proyecto consta de dos pipelines paralelos: una primera aproximación "
        "que trabaja sobre la curva de luz cruda con una BiLSTM (resultados "
        "insatisfactorios, AUC ≈ 0.54), y una segunda aproximación basada en "
        "phase-folding al período orbital y una red Conv1D + BiLSTM sobre la "
        "curva plegada (AUC test 0.908 antes de las mejoras documentadas en este "
        "informe).")
    para(doc,
        "Tras una auditoría exhaustiva se identificaron y corrigieron varios "
        "problemas del pipeline original — incluyendo una inconsistencia crítica "
        "en la normalización entre entrenamiento e inferencia que distorsionaba la "
        "señal en un factor de aproximadamente 16× — y se incorporaron mejoras "
        "alineadas con el estado del arte: arquitectura dual-view tipo Astronet "
        "(Shallue & Vanderburg, 2018), búsqueda Bayesiana de hiperparámetros con "
        "Optuna, integración del algoritmo Transit Least Squares (Hippke & Heller, "
        "2019) para detección de período en inferencia, y eliminación de fuga de "
        "información entre splits mediante GroupKFold por identificador estelar.")
    para(doc,
        "En una segunda fase de desarrollo, el dataset se rediseñó en dos etapas. "
        "Primero se corrigió el tratamiento de sistemas multi-planeta: cada objeto "
        "de interés (KOI) confirmado pasó a ser una muestra independiente con su "
        "propia efeméride, elevando el número de positivos de 678 a 983. Sobre este "
        "conjunto más difícil, una búsqueda Bayesiana honesta reveló que el AUC "
        "de validación cruzada real es de 0.972 — no el 0.993 que reportaba una "
        "métrica obsoleta heredada del dataset anterior. Posteriormente, el filtro "
        "estelar de tipo solar se eliminó por completo, ampliando la cobertura a "
        "las 1973 estrellas anfitrionas confirmadas de Kepler de todos los tipos "
        "espectrales (F, G, K, M y gigantes) y llevando el conjunto plegado a 4758 "
        "muestras. Un experimento de generalización confirmó que el modelo, "
        "entrenado originalmente solo con estrellas tipo Sol, reconoce tránsitos en "
        "todos los tipos con recall entre 86 % y 95 %, y que su limitación real es "
        "la detectabilidad (planetas pequeños y poco profundos), no el tipo de "
        "estrella anfitriona. El modelo final, reentrenado sobre el dataset "
        "ampliado, mejora en AUC, recall y precisión respecto al anterior cuando "
        "ambos se evalúan sobre el mismo conjunto de prueba independiente.")


def write_intro(doc):
    chapter(doc, "Capítulo 1. Introducción")

    heading(doc, "1.1 La búsqueda de exoplanetas", level=2)
    para(doc,
        "Desde el descubrimiento del primer exoplaneta orbitando una estrella de "
        "secuencia principal (51 Pegasi b, Mayor & Queloz, 1995), la detección "
        "sistemática de mundos fuera del sistema solar se ha convertido en una de "
        "las áreas más activas de la astrofísica observacional. A la fecha de "
        "redacción de este documento se han confirmado más de 5500 exoplanetas, "
        "una fracción significativa de los cuales fueron detectados con el método "
        "de tránsitos.")

    heading(doc, "1.2 El método de tránsito", level=2)
    para(doc,
        "Un tránsito ocurre cuando un planeta pasa frente al disco estelar visto "
        "desde la Tierra. Esto produce una caída periódica en el brillo aparente "
        "de la estrella, con profundidad proporcional al cuadrado de la razón "
        "entre los radios planetario y estelar. Para un planeta tipo Júpiter "
        "orbitando una estrella tipo Sol, la profundidad es del orden del 1%; "
        "para un planeta tipo Tierra, apenas del 0.01% — del orden o menor que "
        "el ruido fotométrico de los mejores instrumentos.")
    para(doc,
        "Frente a esta dificultad, la estrategia clásica consiste en (1) observar "
        "la misma estrella durante períodos largos (años), (2) buscar señales "
        "periódicas mediante el algoritmo Box Least Squares (BLS, Kovács et al., "
        "2002), (3) plegar la curva al período candidato y promediar muchas "
        "órbitas para reducir el ruido, y (4) confirmar el candidato con "
        "observaciones complementarias.")

    heading(doc, "1.3 La misión Kepler", level=2)
    para(doc,
        "La misión Kepler de NASA (2009-2018) observó continuamente un campo de "
        "aproximadamente 115 grados cuadrados en la constelación del Cisne, "
        "monitoreando el brillo de más de 150 000 estrellas con cadencia de 30 "
        "minutos durante 4 años. Su pipeline oficial identificó alrededor de "
        "9500 Kepler Objects of Interest (KOIs), de los cuales aproximadamente "
        "2700 se confirmaron como planetas reales. El resto está clasificado como "
        "false positive (típicamente variables eclipsantes que mimetizan tránsitos) "
        "o candidate (señales reales pero sin confirmación final).")

    heading(doc, "1.4 Objetivo y motivación del proyecto", level=2)
    para(doc,
        "El proyecto NewWorlds tiene como objetivo construir, desde cero, un "
        "clasificador binario que ingiera curvas de luz Kepler procesadas (y "
        "potencialmente TESS) y prediga la presencia o ausencia de una señal de "
        "tránsito planetario. La motivación es doble: por un lado, comprender en "
        "profundidad cada componente del pipeline (desde la descarga de "
        "archivos FITS hasta la arquitectura de la red); por otro, contar con un "
        "sistema funcional que pueda aplicarse en modo descubrimiento a estrellas "
        "sin confirmación previa.")


def write_marco(doc):
    chapter(doc, "Capítulo 2. Marco teórico")

    heading(doc, "2.1 Fundamento del tránsito planetario", level=2)
    para(doc,
        "Un tránsito se caracteriza por tres parámetros físicos fundamentales:")
    bullets(doc, [
        "Período orbital P (días): tiempo entre tránsitos consecutivos.",
        "Tiempo del primer tránsito T0 (días BJD): instante de referencia en el "
        "que el planeta pasa por el centro del disco estelar.",
        "Duración del tránsito (horas o fracción de día): tiempo que el planeta "
        "tarda en cruzar el disco estelar visto en proyección.",
    ])
    para(doc,
        "Cuando estos tres parámetros son conocidos, la curva de luz puede "
        "plegarse en fase orbital y los tránsitos individuales se superponen, "
        "amplificando la señal frente al ruido fotométrico por un factor "
        "aproximado de √N (donde N es el número de tránsitos observados).")

    heading(doc, "2.2 Phase folding y binning", level=2)
    para(doc,
        "El phase folding consiste en transformar el tiempo absoluto t en una "
        "fase φ ∈ [-0.5, 0.5) mediante la operación φ = ((t - T0) mod P) / P. "
        "Tras esta transformación, los tránsitos quedan alineados en torno a "
        "φ = 0. El binning posterior divide el eje de fase en N bins uniformes "
        "y calcula la mediana del flujo en cada bin, reduciendo aún más el ruido "
        "puntual.")
    para(doc,
        "En el proyecto se utiliza N = 200 bins para la denominada vista global "
        "(rango completo de fase) y N = 61 bins para la vista local (rango "
        "± 3 duraciones del tránsito alrededor de T0). La elección de N = 200 "
        "sigue la convención de Shallue & Vanderburg (2018), quienes mostraron "
        "empíricamente que este es un compromiso razonable entre resolución y "
        "ruido por bin para datos Kepler de cadencia larga.")

    heading(doc, "2.3 Box Least Squares (BLS)", level=2)
    para(doc,
        "BLS (Kovács et al., 2002) es el algoritmo estándar para la detección "
        "automática de señales de tránsito en series fotométricas. Sobre una "
        "grilla densa de períodos candidatos, BLS busca el ajuste óptimo de una "
        "función de caja (transit-shape ideal) y reporta como mejor período "
        "aquel donde la potencia del ajuste es máxima. Su simplicidad y "
        "velocidad — del orden de segundos por curva — lo convierten en la "
        "elección por defecto para procesamiento masivo.")
    para(doc,
        "BLS tiene dos limitaciones importantes para señales débiles: (1) "
        "asume forma de caja perfecta, ignorando el ingreso y egreso suaves "
        "causados por el oscurecimiento de borde estelar; y (2) es propenso a "
        "encontrar alias armónicos (P/2, 2P, P/3) que se confunden con el "
        "período real.")

    heading(doc, "2.4 Transit Least Squares (TLS)", level=2)
    para(doc,
        "TLS (Hippke & Heller, 2019) reemplaza la caja por una plantilla "
        "limb-darkened basada en el modelo de Mandel-Agol (2002). Esto produce "
        "tres ventajas sobre BLS:")
    bullets(doc, [
        "Mayor sensibilidad para planetas pequeños (super-Tierras y menores), "
        "donde el ingreso/egreso suave es relativamente más significativo.",
        "Mejor recuperación de órbitas largas (P > 100 días) con apenas 1-2 "
        "tránsitos observados.",
        "Menor tasa de alias armónicos en el periodograma resultante.",
    ])
    para(doc,
        "El costo computacional de TLS es entre 100× y 200× mayor que BLS — "
        "en el hardware del proyecto (Python 3.14, Windows 11, 12 cores) una "
        "curva Kepler completa de 51 000 puntos requiere aproximadamente 22 "
        "minutos con TLS frente a 10 segundos con BLS. Esto motiva una "
        "estrategia híbrida: BLS para procesamiento masivo de entrenamiento "
        "y TLS para inferencia per-estrella, donde la precisión justifica el "
        "tiempo.")

    heading(doc, "2.5 Redes neuronales para series temporales", level=2)
    para(doc,
        "El proyecto utiliza una arquitectura híbrida Conv1D + BiLSTM. Los "
        "bloques convolucionales 1D extraen características locales de la curva "
        "plegada (forma del tránsito, asimetrías, ruido), mientras que la "
        "BiLSTM (Long Short-Term Memory bidireccional) integra el contexto a lo "
        "largo de la fase, permitiendo al modelo distinguir un tránsito real "
        "(profundidad coherente, contexto plano) de un eclipse parcial o una "
        "modulación estelar.")
    para(doc,
        "Se eligió esta combinación, en lugar de una BiLSTM pura sobre la curva "
        "cruda, tras observar empíricamente que la versión cruda no converge "
        "(AUC ≈ 0.54 sobre 4000 puntos resampleados). La razón principal es la "
        "longitud excesiva de la secuencia para una LSTM: con 65 000 puntos, "
        "los gradientes se atenúan exponencialmente y la red no captura la "
        "estructura del tránsito.")


def write_datos(doc):
    chapter(doc, "Capítulo 3. Datos y catálogos")

    heading(doc, "3.1 Catálogos utilizados", level=2)
    para(doc, "El proyecto integra tres fuentes principales:")
    bullets(doc, [
        "NASA Exoplanet Archive (NEA), tabla cumulative: contiene los 9500 KOIs "
        "con disposición CONFIRMED, CANDIDATE o FALSE POSITIVE, junto a sus "
        "parámetros orbitales (koi_period, koi_time0bk, koi_duration, koi_depth, "
        "koi_prad, etc.).",
        "Berger et al. (2020), J/AJ/159/280: catálogo de 186 000 estrellas "
        "Kepler con parámetros estelares refinados mediante datos Gaia DR2 "
        "(temperatura efectiva Teff, gravedad superficial log g, distancia en "
        "parsecs). Permite filtrar por tipo solar y ordenar por proximidad.",
        "Slawson et al. (2011), J/AJ/142/160: catálogo de 2177 binarias "
        "eclipsantes Kepler. Se utiliza para excluir estas estrellas del "
        "conjunto de negativos no-KOI, ya que producen señales periódicas "
        "fácilmente confundibles con tránsitos planetarios.",
    ])

    heading(doc, "3.2 Evolución del dataset", level=2)
    para(doc,
        "El conjunto de entrenamiento atravesó tres configuraciones sucesivas a "
        "lo largo del proyecto. Comprender esta evolución es importante porque "
        "las métricas reportadas en la literatura interna del proyecto "
        "corresponden a datasets de dificultad creciente y no son directamente "
        "comparables entre sí.")

    bold_run(para(doc, ""), "Etapa 1 — Dataset experimental inicial (1778 muestras).").italic = False
    para(doc, "Composición original con filtro estelar de tipo solar "
              "(5300 ≤ Teff ≤ 6300 K, 4.0 ≤ log g ≤ 4.5):")
    bullets(doc, [
        "678 positivos: estrellas con planeta confirmado (koi_disposition = "
        "CONFIRMED). Una única muestra por estrella.",
        "791 negativos clase 'FP KOI': estrellas con disposición FALSE "
        "POSITIVE. Son los negativos más difíciles, dado que la pipeline DR25 "
        "los detectó como candidatos antes de descartarlos.",
        "309 negativos clase 'no-KOI': estrellas tipo solar ausentes de toda "
        "lista KOI y del catálogo de binarias eclipsantes.",
    ])

    bold_run(para(doc, ""), "Etapa 2 — Corrección multi-planeta (1959 muestras).").italic = False
    para(doc,
        "El pipeline original aplicaba drop_duplicates(kepid), reteniendo un "
        "único KOI por estrella. En sistemas multi-planeta esto descartaba "
        "tránsitos reales y confundía el etiquetado (una estrella con un planeta "
        "confirmado y un falso positivo podía entrar solo como negativo). Se "
        "eliminó esa deduplicación: cada KOI es ahora una muestra independiente "
        "con su propia efeméride (koi_period, koi_time0bk). El número de "
        "positivos subió de 678 a 983 (+45 %), con un total de 1959 muestras "
        "plegadas (983 positivos, 976 negativos). Para evitar fuga de "
        "información, todas las muestras de un mismo kepid se mantienen en el "
        "mismo fold mediante GroupKFold (véase sección 6.2).")

    bold_run(para(doc, ""), "Etapa 3 — Ampliación a todos los tipos estelares (4758 muestras).").italic = False
    para(doc,
        "El filtro estelar de tipo solar limitaba el universo a ~678 estrellas "
        "anfitrionas. Un experimento de generalización (sección 7.10) demostró "
        "que el modelo reconoce tránsitos en todos los tipos espectrales, lo que "
        "justificó eliminar el filtro por completo. El catálogo pasó a cubrir las "
        "1973 estrellas anfitrionas confirmadas de Kepler (prácticamente el "
        "universo total: 1974), con temperaturas efectivas entre 2703 K y "
        "9565 K — incluyendo enanas M, estrellas F/A y gigantes. La composición "
        "final del conjunto plegado es:")
    bullets(doc, [
        "2741 positivos (label = 1): KOIs confirmados de 1973 estrellas de "
        "todos los tipos espectrales.",
        "2017 negativos (label = 0): predominantemente FP KOIs, complementados "
        "con estrellas no-KOI, filtrando en ambos casos las binarias "
        "eclipsantes del catálogo Slawson (2011).",
    ])
    para(doc,
        "En esta etapa se corrigió además un sesgo del filtro de binarias "
        "eclipsantes: originalmente solo se aplicaba a los negativos no-KOI, "
        "dejando entrar como negativos 1186 estrellas FP-KOI que en realidad son "
        "binarias eclipsantes (25 % del pool de FP KOIs). El filtro ahora se "
        "aplica a ambas fuentes de negativos.")
    para(doc,
        "La elección de FP KOIs como negativos predominantes — en lugar de "
        "estrellas no-KOI — incrementa deliberadamente la dificultad: el problema "
        "deja de ser 'tránsito vs ruido' para volverse 'tránsito planetario real "
        "vs señal periódica engañosa'. Los AUC obtenidos son por tanto menores "
        "que los de versiones con negativos triviales, pero mucho más "
        "informativos del rendimiento esperado en producción.")


def write_pipeline(doc):
    chapter(doc, "Capítulo 4. Pipeline de procesamiento")

    heading(doc, "4.1 Visión general", level=2)
    para(doc, "El pipeline completo consta de cuatro etapas secuenciales:")
    numbered(doc, [
        "Descarga de catálogos (src/download.py): construye los archivos "
        "data/raw/labels_positive.csv y data/raw/labels_negative.csv "
        "consultando NEA, Vizier (Berger+2020, Slawson+2011).",
        "Descarga y limpieza de curvas de luz (src/preprocess.py + "
        "src/pipeline.py): por cada estrella en los catálogos, descarga los "
        "archivos FITS de cadencia larga via lightkurve, aplica detrending y "
        "normalización, y exporta a data/processed/KIC_<id>_label{0,1}.csv.",
        "Phase folding y binning (src/preprocess_fold.py): por cada curva "
        "procesada, calcula la vista global (200 bins) y la vista local (61 "
        "bins) y las escribe a data/folded/ y data/folded_local/ "
        "respectivamente.",
        "Entrenamiento (src/train_fold.py o src/train_optuna.py): construye "
        "el modelo, entrena con validación cruzada, y persiste el mejor en "
        "models/best_model_*.pth.",
    ])

    heading(doc, "4.2 Descarga y limpieza de curvas (pipeline.py)", level=2)
    para(doc,
        "La función pipeline.download_and_clean() encapsula la cadena completa "
        "de pre-procesamiento de una curva individual y se utiliza tanto en "
        "entrenamiento (vía preprocess.py) como en inferencia (vía predict.py). "
        "Su unificación elimina el riesgo de divergencia silenciosa entre los "
        "dos contextos. Las operaciones son:")
    numbered(doc, [
        "Búsqueda de los archivos de cadencia larga via "
        "lightkurve.search_lightcurve(); fallback a cualquier cadencia si "
        "no hay resultados.",
        "Descarga y stitching de todos los trimestres disponibles.",
        "Remoción de NaN.",
        "Detrending suave con flatten(window_length=401), equivalente a una "
        "ventana móvil de aproximadamente 8 días — suficiente para remover "
        "variabilidad estelar sin afectar tránsitos típicos.",
        "Normalización por mediana: flujo dividido por su mediana global.",
        "Clipping asimétrico: descarta puntos por encima de 5σ "
        "(cosmic rays, outliers brillantes) pero preserva todo hasta 20σ por "
        "debajo, evitando eliminar los puntos más profundos del tránsito, "
        "que son justamente la señal de interés.",
    ])

    heading(doc, "4.3 Phase folding y binning", level=2)
    para(doc,
        "Para los positivos del catálogo, el período P y la efeméride T0 se "
        "toman directamente de NEA (koi_period, koi_time0bk). Para los "
        "negativos de tipo 'no-KOI', se ejecuta BLS sobre la curva limpia para "
        "encontrar un período espurio dominante (cualquier modulación periódica "
        "presente en el ruido) y se pliega en ese período. Esto permite "
        "presentar al modelo tanto curvas plegadas correctamente como falsas, "
        "lo que es crucial para que aprenda a discriminar.")
    para(doc,
        "La vista local se calcula a partir de la curva plegada considerando "
        "solo el rango |fase × P| < 3 × duración. El binning de cada vista se "
        "realiza con lightkurve.LightCurve.bin(bins=N), que utiliza la media "
        "como agregación por defecto. Bins vacíos se rellenan por interpolación "
        "lineal de los bins válidos adyacentes.")
    para(doc,
        "La normalización robusta — (x − mediana) / IQR — se aplica DESPUÉS "
        "del binning, sobre los 200 (o 61) valores agregados. Esto fue una "
        "corrección clave introducida durante la sesión de mejoras "
        "(ver Capítulo 6).")


def write_modelo(doc):
    chapter(doc, "Capítulo 5. Arquitectura del modelo")

    heading(doc, "5.1 Aproximaciones evaluadas", level=2)
    para(doc,
        "El proyecto evaluó dos arquitecturas radicalmente distintas, con "
        "resultados muy diferentes:")
    bullets(doc, [
        "Aproximación A — BiLSTM sobre curva cruda resampleada a 4000 puntos. "
        "AUC validación obtenido: 0.54. El modelo no convergió: la longitud "
        "excesiva de la secuencia hace que los gradientes se atenúen "
        "exponencialmente y la señal del tránsito (decenas de puntos) se "
        "pierda entre las decenas de miles de puntos de ruido. Esta "
        "aproximación se mantiene en el repositorio únicamente como "
        "experimento de referencia.",
        "Aproximación B — Conv1D + BiLSTM sobre curva plegada a 200 bins. "
        "AUC test obtenido: 0.908 (antes de las mejoras documentadas en este "
        "informe). Esta es la arquitectura productiva del proyecto.",
    ])

    heading(doc, "5.2 Arquitectura productiva: Conv1D + BiLSTM dual-view", level=2)
    para(doc,
        "Tras las mejoras de la sesión actual, la arquitectura productiva "
        "incorpora una rama Conv1D paralela sobre la vista local, en línea "
        "con la arquitectura Astronet propuesta por Shallue & Vanderburg "
        "(2018) para clasificación de tránsitos Kepler. El flujo es:")

    para(doc, "Rama global (vista de 200 bins):")
    bullets(doc, [
        "Conv1D(1 → 16, kernel=5) + ReLU + MaxPool1d(2): salida (16, 100)",
        "Conv1D(16 → 32, kernel=3) + ReLU + MaxPool1d(2): salida (32, 50)",
        "Permutación a (50, 32) para entrada a BiLSTM",
        "BiLSTM(input=32, hidden=32, bidirectional=True): salida hidden (64,)",
    ])

    para(doc, "Rama local (vista de 61 bins):")
    bullets(doc, [
        "Conv1D(1 → 16, kernel=5) + ReLU + MaxPool1d(2): salida (16, 30)",
        "Conv1D(16 → 32, kernel=3) + ReLU + MaxPool1d(2): salida (32, 15)",
        "Flatten + Linear(32×15 → 32) + ReLU: embedding (32,)",
    ])

    para(doc, "Concatenación y clasificador:")
    bullets(doc, [
        "Concatenación: 64 (global) + 1 (shape_feat) + 32 (local) = 97",
        "Dropout(p=0.3) + Linear(97 → 1)",
        "Salida: logit crudo (BCEWithLogitsLoss aplica sigmoid internamente)",
    ])

    para(doc,
        "El parámetro shape_feat es una característica auxiliar que mide la "
        "fracción de bins por debajo de la mitad de la profundidad del "
        "tránsito; tránsitos planetarios típicos producen valores entre "
        "0.005 y 0.05 (señal angosta), mientras que variables eclipsantes y "
        "modulaciones producen valores entre 0.07 y 0.30 (señal ancha). "
        "Esta característica fue incorporada en una sesión previa y se "
        "mantiene en la arquitectura actual.")

    para(doc,
        "Recuento de parámetros entrenables: 18 626 en la configuración solo "
        "global (compatible con modelos previos) y 35 714 en la configuración "
        "dual-view activada. Ambas configuraciones se mantienen disponibles "
        "para retro-compatibilidad.")

    heading(doc, "5.3 Función de pérdida y optimización", level=2)
    bullets(doc, [
        "Pérdida: BCEWithLogitsLoss con pos_weight = n_negativos / n_positivos "
        "en entrenamiento (compensa desbalance de clases) y sin pos_weight en "
        "evaluación (reporta pérdida real).",
        "Optimizador: Adam con learning rate y weight_decay configurables.",
        "Scheduler: ReduceLROnPlateau(patience=5, factor=0.5).",
        "Clipping de gradiente: nn.utils.clip_grad_norm_(max_norm=1.0).",
        "Early stopping: patience=10 épocas sobre AUC de validación.",
    ])


def write_mejoras(doc):
    chapter(doc, "Capítulo 6. Mejoras implementadas")
    para(doc,
        "Este capítulo documenta las mejoras implementadas en el pipeline. Las "
        "secciones 6.1 a 6.7 corresponden a la sesión de auditoría inicial "
        "(Tier 1); las secciones 6.8 a 6.10 documentan una segunda tanda de "
        "trabajo posterior, centrada en el rediseño del dataset. Cada mejora "
        "corresponde a uno o más commits en la rama experimental del "
        "repositorio.")

    heading(doc, "6.1 Corrección del bug de normalización", level=2)
    bold_run(para(doc, ""), "Commit: ").italic = True
    code(doc, "e402b75 — Fix: apply normalize_robust AFTER folding")
    para(doc,
        "Se identificó una inconsistencia crítica entre el camino de "
        "entrenamiento y el de inferencia en la normalización robusta:")
    bullets(doc, [
        "En entrenamiento (preprocess_fold.py original): normalize_robust se "
        "aplicaba sobre los 65 000 puntos crudos ANTES de plegar y binear.",
        "En inferencia (predict.py): normalize_robust se aplicaba sobre los "
        "200 valores ya bineados DESPUÉS de plegar.",
    ])
    para(doc,
        "Dado que normalize_robust escala dividiendo por (p84 − p16)/2, y "
        "este IQR se calcula sobre el array de entrada, los dos caminos "
        "producen escalas drásticamente distintas: la versión 'antes' escala "
        "por el ruido a nivel puntual (típicamente IQR ≈ 0.001), mientras "
        "que la versión 'después' escala por la dispersión inter-bin "
        "(típicamente IQR ≈ 1.0). El factor de diferencia medido fue "
        "aproximadamente 16×.")
    para(doc,
        "Verificación post-fix: training e inferencia ahora producen valores "
        "bit-idénticos en el mismo archivo de entrada (max abs diff = 0.0). "
        "Este era probablemente el factor más importante limitando la "
        "generalización del modelo.")

    heading(doc, "6.2 GroupKFold por identificador estelar", level=2)
    bold_run(para(doc, ""), "Commit: ").italic = True
    code(doc, "9bcd211 — Tier 1 fixes")
    para(doc,
        "La función build_datasets() original usaba sklearn.train_test_split "
        "estratificado por etiqueta. Esto permite que dos curvas de la "
        "misma estrella (caso de multi-planeta futuro o duplicados "
        "accidentales) terminen en splits distintos — generando "
        "data leakage que infla artificialmente el AUC reportado.")
    para(doc,
        "Se introdujo una función auxiliar _group_stratified_split() que "
        "agrupa por kic_id antes de estratificar por etiqueta, garantizando "
        "que ningún identificador estelar aparezca en train y test "
        "simultáneamente. Análogamente, en train_cv.py se reemplazó "
        "StratifiedKFold por StratifiedGroupKFold con groups=kic_id. "
        "Verificación post-cambio: intersección train ∩ test = 0, intersección "
        "train ∩ val = 0, intersección val ∩ test = 0.")

    heading(doc, "6.3 Vista local + global (Astronet)", level=2)
    bold_run(para(doc, ""), "Commit: ").italic = True
    code(doc, "c49d235 — Tier 1.1: Local + Global view (Astronet-style dual branch)")
    para(doc,
        "Se incorporó una segunda rama Conv1D paralela sobre una vista local "
        "de la curva plegada — 61 bins comprimiendo el rango ±3 duraciones de "
        "tránsito alrededor de T0. Los embeddings de ambas ramas se "
        "concatenan antes de la cabeza FC.")
    para(doc,
        "La vista local resuelve la forma del tránsito (ingreso, fondo plano, "
        "egreso) que en la vista global ocupa apenas 1-2 bins. Shallue & "
        "Vanderburg (2018) reportaron un incremento de aproximadamente +0.04 "
        "en AUC al introducir esta arquitectura dual-view sobre Kepler.")
    para(doc,
        "La implementación es retro-compatible: el flag use_local_view=False "
        "en FoldedTransitClassifier reproduce exactamente la arquitectura "
        "previa (18 626 parámetros), mientras que use_local_view=True activa "
        "la rama local (35 714 parámetros).")

    heading(doc, "6.4 Clipping asimétrico", level=2)
    para(doc,
        "El clipping σ original era simétrico: descartaba puntos con "
        "|x − mediana| > 5σ. Dado que los tránsitos producen caídas "
        "significativas en el flujo — frecuentemente por encima de 5σ — el "
        "clipping simétrico estaba descartando justamente los puntos más "
        "informativos. Se reemplazó por un clipping asimétrico: descarta solo "
        "los puntos con x − mediana > 5σ (cosmic rays, outliers brillantes) "
        "y conserva todos los puntos hasta 20σ por debajo de la mediana "
        "(tránsitos profundos legítimos).")

    heading(doc, "6.5 Búsqueda Bayesiana con Optuna", level=2)
    bold_run(para(doc, ""), "Commit: ").italic = True
    code(doc, "fa448b7 — Tier 1.8: Optuna Bayesian search replacing random search")
    para(doc,
        "El módulo original train_cv.py utilizaba random search de 20 "
        "configuraciones sobre 4 hiperparámetros (lr, hidden_size, dropout, "
        "weight_decay). Se reemplazó por una búsqueda Bayesiana basada en "
        "Tree Parzen Estimator (TPE) sobre 10 hiperparámetros:")
    bullets(doc, [
        "lr: log-uniforme entre 1e-5 y 1e-2",
        "weight_decay: log-uniforme entre 1e-7 y 1e-2",
        "head_dropout: uniforme entre 0.0 y 0.6",
        "hidden_size: categórico en {16, 32, 64, 128}",
        "batch_size: categórico en {8, 16, 32, 64}",
        "num_lstm_layers: categórico en {1, 2}",
        "lstm_internal_dropout: condicional (solo si num_lstm_layers ≥ 2)",
        "conv1_filters: categórico en {8, 16, 32}",
        "conv2_filters: categórico en {16, 32, 64}",
        "kernel1: categórico en {3, 5, 7} | kernel2: categórico en {3, 5}",
    ])
    para(doc,
        "Optuna integra MedianPruner: tras 10 épocas, los trials cuya métrica "
        "está por debajo de la mediana del histórico se cortan tempranamente, "
        "ahorrando entre 30% y 50% de tiempo de cómputo. El estudio se "
        "persiste en SQLite (models/optuna_study.db), permitiendo "
        "interrumpir y reanudar la búsqueda sin perder el histórico de "
        "trials previos.")

    heading(doc, "6.6 Integración de TLS real", level=2)
    bold_run(para(doc, ""), "Commit: ").italic = True
    code(doc, "012f6dc — Tier 2.8: TLS for inference (real Transit Least Squares)")
    para(doc,
        "La función find_tls_periods del pipeline original estaba mal "
        "nombrada: implementaba en realidad astropy.timeseries.BoxLeastSquares "
        "con objetivo SNR, una variante de BLS — no TLS. Se reemplazó por la "
        "implementación real del paquete transitleastsquares (Hippke & "
        "Heller, 2019), basada en plantillas Mandel-Agol con limb darkening.")
    para(doc,
        "Decisión arquitectónica: tras medir empíricamente que TLS sobre una "
        "curva Kepler completa requiere aproximadamente 22 minutos (versus "
        "10 segundos de BLS), se adoptó una estrategia híbrida:")
    bullets(doc, [
        "En el preprocess masivo de entrenamiento (1779 curvas): se mantiene "
        "BLS por velocidad. Costo total: aproximadamente 5 horas.",
        "En inferencia per-estrella (predict.py): se utiliza TLS con "
        "n_peaks = 1 (búsqueda del mejor candidato). Costo aproximado: "
        "22 minutos por estrella, justificado por la precisión adicional.",
        "Como opción avanzada (flag --use-tls en preprocess_fold.py): "
        "permite usar TLS también en batch. Costo estimado: aproximadamente "
        "250 horas para los 678 positivos en modo BLS-equivalente. El "
        "script es idempotente y soporta procesamiento en bloques.",
    ])
    para(doc,
        "Verificación: TLS aplicado a KIC 10963065 (catálogo P = 2.4650 días) "
        "recuperó P = 2.4650 días con SDE = 25.1.")

    heading(doc, "6.7 Reproducibilidad y robustez", level=2)
    para(doc, "Mejoras menores pero importantes para la integridad del proceso:")
    bullets(doc, [
        "src/seed.py: función set_seed(42) que fija random, numpy.random, "
        "torch.manual_seed y torch.cuda.manual_seed_all. Invocada al inicio "
        "de train_fold.py, train_cv.py, train_optuna.py, predict.py y "
        "diagnose_errors.py.",
        "src/pipeline.py: extracción de la función download_and_clean() "
        "previamente duplicada en preprocess.py y predict.py. Elimina la "
        "posibilidad de divergencia silenciosa entre los dos caminos.",
        "src/diagnose_errors.py: nuevo script que reconstruye el split de "
        "test, ejecuta inferencia con el mejor modelo, y cruza falsos "
        "negativos/positivos contra NEA para categorizarlos por período, "
        "profundidad, radio planetario y SNR.",
        "Sincronización de history_fold.json tras CV (train_cv.py): el "
        "dashboard Streamlit mostraba números desactualizados; ahora el "
        "history del reentreno final se persiste consistentemente.",
        "Robustez en normalize_robust: maneja arrays vacíos o todo-NaN "
        "retornando None, los callers detectan y omiten la curva afectada "
        "sin abortar el batch completo.",
    ])

    heading(doc, "6.8 Tratamiento de sistemas multi-planeta", level=2)
    para(doc,
        "Se eliminó el drop_duplicates(kepid) que retenía un único KOI por "
        "estrella. Cada KOI confirmado pasó a ser una muestra independiente, "
        "nombrada KIC_<kepid>_<koi>_label<L>.csv, plegada con su propia "
        "efeméride del catálogo. Esto elevó los positivos de 678 a 983 y, más "
        "importante, corrigió etiquetados erróneos en sistemas donde coexisten "
        "planetas confirmados y falsos positivos. La detección multi-planeta se "
        "extendió también a la inferencia: predict.py busca hasta cinco "
        "candidatos por estrella con un corte adaptativo por significancia "
        "(SDE), clasificando cada uno por separado.")

    heading(doc, "6.9 Ampliación a todos los tipos estelares y filtro EB", level=2)
    para(doc,
        "El filtro estelar de download.py se volvió configurable (flag "
        "--all-star-types), permitiendo cubrir el universo completo de "
        "estrellas anfitrionas confirmadas de Kepler en lugar de solo el tipo "
        "solar. Se corrigieron además dos defectos del muestreo de negativos:")
    bullets(doc, [
        "El filtro de binarias eclipsantes (Slawson 2011) solo se aplicaba a "
        "los negativos no-KOI; ahora se aplica también a los FP KOIs, "
        "descartando 1186 binarias eclipsantes que entraban como negativos.",
        "El join con el catálogo Berger pasó de inner a left, evitando "
        "descartar silenciosamente estrellas anfitrionas ausentes de Gaia.",
        "La selección de negativos prioriza las estrellas ya descargadas, "
        "evitando desperdiciar trabajo previo al ampliar el catálogo.",
    ])

    heading(doc, "6.10 Corrección del cruce por KOI en diagnóstico", level=2)
    para(doc,
        "El script diagnose_errors.py cruzaba los errores del modelo contra "
        "NEA colapsando por estrella (quedándose con el KOI de mayor "
        "koi_score). En sistemas multi-planeta —el 27.9 % del dataset— esto "
        "asignaba a cada error los parámetros de un KOI distinto al que la "
        "muestra realmente representaba, y de forma sesgada: el KOI de mayor "
        "score tiende a ser el más grande y profundo, de modo que los errores "
        "se reportaban como más fáciles de lo que eran. Se corrigió cruzando "
        "por el par (kepid, koi_id) exacto, con un respaldo por estrella solo "
        "para negativos sin KOI propio.")


def write_estado(doc):
    chapter(doc, "Capítulo 7. Estado actual y resultados")

    heading(doc, "7.1 Métricas previas a las mejoras", level=2)
    para(doc,
        "Las métricas reportadas en el modelo previo (best_model_cv.pth con "
        "el bug de normalización y sin vista local) eran:")
    bullets(doc, [
        "AUC validación (5-fold CV): 0.875 ± 0.032",
        "AUC test (held-out 15%): 0.908",
        "Precision: 0.84 | Recall: 0.78",
        "Mejor configuración del random search: lr=1e-3, hidden_size=32, "
        "dropout=0.4, weight_decay=1e-5",
    ])
    para(doc,
        "Estas métricas se obtuvieron con: (a) inconsistencia de "
        "normalización train/inferencia, (b) sin GroupKFold (posible "
        "leakage entre splits), (c) sin vista local, (d) random search de "
        "20 configuraciones sobre 4 hiperparámetros.")

    heading(doc, "7.2 Verificación empírica del bug de normalización", level=2)
    para(doc,
        "Tras el commit e402b75, una comparación directa entre los archivos "
        "data/folded/ regenerados y la versión buggy preservada en "
        "data/folded_old_buggy/ muestra la magnitud del problema:")
    code(doc,
         "Archivo viejo (buggy):    IQR/2 = 0.07-0.56  (escala comprimida)\n"
         "Archivo nuevo (correcto): IQR/2 = 1.000      (escala uniforme)\n"
         "Tránsito KIC 10004519:    -0.71 (viejo)  →  -27.30 (nuevo)")
    para(doc,
        "El tránsito típico se amplifica en aproximadamente un factor 40× "
        "en términos relativos. El modelo previamente entrenado veía la señal "
        "comprimida y al desplegarse en inferencia operaba en un régimen "
        "distinto de aquel para el que fue entrenado — una manifestación "
        "clásica de domain shift.")

    heading(doc, "7.3 Benchmarks de tiempo (BLS vs TLS)", level=2)
    para(doc,
        "Se midió empíricamente el tiempo de búsqueda de período sobre una "
        "curva Kepler completa de 51 892 puntos (KIC 10963065) en el hardware "
        "del proyecto:")
    bullets(doc, [
        "BLS (astropy con objetivo SNR, grid escalonado 0.5-300 días): "
        "aproximadamente 10 segundos.",
        "TLS (transitleastsquares 1.32, rango 0.5-30 días): 22.6 minutos.",
        "Ratio: TLS es aproximadamente 135× más lento que BLS en este caso.",
    ])
    para(doc,
        "Esta diferencia justifica la estrategia híbrida del proyecto: BLS "
        "para procesamiento batch (1779 curvas en aproximadamente 5 horas) "
        "y TLS para inferencia per-estrella (aproximadamente 22 minutos por "
        "estrella).")

    heading(doc, "7.4 Estado del dataset regenerado (Fase 1)", level=2)
    para(doc,
        "Tras la regeneración completa con el pipeline corregido, en la Fase 1 "
        "(previa a la corrección multi-planeta) el dataset era:")
    bullets(doc, [
        "data/folded/: 1778 archivos (vista global, 200 bins cada uno).",
        "data/folded_local/: 1767 archivos (vista local, 61 bins). Los 11 "
        "faltantes corresponden a curvas donde la estimación de duración "
        "vía BLS falla (curvas demasiado cortas o ruidosas).",
        "Composición: 678 label=1 (positivos), 1100 label=0 (negativos).",
    ])
    para(doc,
        "Este es el punto de partida; las secciones 7.8 a 7.12 documentan cómo "
        "el dataset creció hasta las 4758 muestras actuales y cómo cambiaron las "
        "métricas en consecuencia.")

    heading(doc, "7.5 Métricas obtenidas tras Fase 1 (Optuna + reentreno)", level=2)
    para(doc,
        "Nota: las métricas de esta sección corresponden al hito de Fase 1 "
        "(dataset de 1778 muestras, un único KOI por estrella). Una "
        "reevaluación honesta posterior (sección 7.9) mostró que el AUC CV de "
        "0.9932 estaba inflado por proceder de un estudio sobre datos "
        "anteriores; el valor real sobre el dataset multi-planeta es ≈ 0.972. "
        "Se conserva esta sección como registro histórico del proceso.")
    para(doc,
        "Tras regenerar el dataset con la normalización corregida y ejecutar "
        "una corrida parcial de Optuna (64 trials de los 100 planificados: "
        "22 completos y 42 pruneados), se identificó como configuración "
        "ganadora el trial #44 con AUC CV de 0.9932. Esta configuración fue "
        "reentrenada sobre el conjunto train+val completo (1501 muestras) y "
        "evaluada sobre el test set held-out (266 muestras, jamás vistas "
        "durante búsqueda ni entrenamiento).")

    para(doc, "Resultados sobre el test set:")
    bullets(doc, [
        "AUC test: 0.9896",
        "Recall (planetas detectados correctamente): 97 % — 99 de 102 "
        "planetas reales detectados; 3 falsos negativos.",
        "Precision (planetas predichos): 92 % — 9 falsos positivos entre 164 "
        "negativos del test.",
        "F1 (clase positiva): 0.94.",
        "Accuracy global: 95 %.",
    ])

    para(doc,
        "Comparación con el estado previo a las mejoras documentadas en este "
        "informe:")
    bullets(doc, [
        "AUC test: 0.908 -> 0.9896 (+0.082).",
        "Recall: 78 % -> 97 % (+19 puntos porcentuales) — la mejora más "
        "significativa, atribuible principalmente al fix de normalización "
        "que estaba comprimiendo la señal del tránsito por un factor de 16x.",
        "Falsos negativos: 22 -> 3.",
        "Precision: 84 % -> 92 % (+8 puntos).",
        "Falsos positivos: 15 -> 9.",
    ])

    heading(doc, "7.6 Configuración óptima encontrada", level=2)
    para(doc,
        "El trial #44 ganador, según la búsqueda Bayesiana, presentó la "
        "siguiente configuración de hiperparámetros:")
    bullets(doc, [
        "Learning rate: 0.00233 (escala media, Adam).",
        "Weight decay: 6.1e-7 (regularización L2 mínima).",
        "Batch size: 32.",
        "Hidden size LSTM: 32 (un único layer BiLSTM).",
        "Filtros convolucionales: conv1=16, conv2=64.",
        "Tamaños de kernel: kernel1=5, kernel2=5.",
        "Dropout en la cabeza FC: 0.133.",
        "Total de parámetros entrenables: 66 498.",
    ])

    para(doc,
        "El reentreno final convergió en 25 épocas (con early stopping de "
        "patience=10), alcanzando el mejor AUC en la época 15 y manteniéndose "
        "por encima de 0.98 desde la época 7 — indicando estabilidad del "
        "modelo. El tiempo total de reentreno fue 2.3 minutos en CPU.")

    para(doc,
        "Los 5 folds individuales del trial #44 durante la fase de búsqueda "
        "presentaron AUCs de [0.9845, 0.9946, 0.9967, 0.9974, 0.9926], "
        "desviación estándar 0.005 — modelo muy estable independientemente "
        "del split de validación.")

    heading(doc, "7.7 Interpretación del resultado", level=2)
    para(doc,
        "El AUC test de 0.9896 sobre un dataset experimental donde los "
        "negativos están dominados por FALSE POSITIVE KOIs (señales que la "
        "pipeline DR25 confundió originalmente con tránsitos) supera "
        "claramente al modelo del branch master (AUC 0.964 sobre dataset más "
        "fácil con negativos no-KOI). La combinación que produjo este "
        "salto fue:")
    numbered(doc, [
        "Fix de normalización (mayor contribución estimada, +0.03 a +0.08).",
        "Vista local Astronet (estimada +0.02 a +0.05).",
        "GroupKFold honesto sin leakage entre splits.",
        "Búsqueda Bayesiana sobre un espacio 10-dimensional vs random "
        "search sobre 4 hiperparámetros previo.",
        "Clipping asimétrico que preserva la profundidad del tránsito.",
    ])

    para(doc,
        "El restante 0.0104 hacia AUC = 1.0 probablemente corresponde a "
        "ruido irreducible: algunos KOIs clasificados como FALSE POSITIVE "
        "podrían ser planetas reales aún no confirmados, y la calidad de "
        "las efemérides del catálogo NEA varía entre estrellas, "
        "introduciendo cierta ambigüedad en las etiquetas.")

    heading(doc, "7.8 Corrección multi-planeta del dataset", level=2)
    para(doc,
        "La Fase 1 arrastraba una limitación de etiquetado: al retener un único "
        "KOI por estrella, los sistemas multi-planeta perdían tránsitos reales. "
        "Un caso documentado es KIC 9230021, con cuatro KOIs (un planeta "
        "confirmado, dos candidatos y un falso positivo): el dataset lo incluía "
        "únicamente como negativo, plegado al período del falso positivo, sin "
        "que el modelo llegara a ver nunca el tránsito del planeta confirmado.")
    para(doc,
        "Al tratar cada KOI como muestra independiente, los positivos pasaron de "
        "678 a 983 (+45 %). Reentrenado sobre este conjunto más realista y "
        "difícil, el modelo alcanzó un AUC test de 0.9750 sobre un test set de "
        "299 muestras. La leve caída respecto al 0.9896 de Fase 1 no es una "
        "regresión: refleja un conjunto de prueba genuinamente más difícil (más "
        "FP KOIs, señales más sutiles) y un etiquetado más honesto.")

    heading(doc, "7.9 Reevaluación honesta con Optuna", level=2)
    para(doc,
        "El valor de AUC CV de 0.9932 asociado al trial #44 provenía de un "
        "estudio Optuna ejecutado sobre el dataset anterior (single-planet, una "
        "sola característica auxiliar), y había quedado obsoleto (stale) en el "
        "archivo cv_results.json. Para obtener un número defendible se ejecutó "
        "una búsqueda Optuna completamente nueva (100 trials, 5 folds, "
        "aproximadamente 10.7 horas) sobre el dataset multi-planeta regenerado.")
    para(doc, "Resultado de la búsqueda honesta:")
    bullets(doc, [
        "AUC de validación cruzada real: 0.9723 ± 0.0065 "
        "(folds: 0.967, 0.975, 0.963, 0.980, 0.977).",
        "Coherente con el AUC test (0.972–0.977), lo que indica ausencia de "
        "sobreajuste — a diferencia del 0.9932 previo, inflado en ≈ 0.02.",
        "Configuración ganadora: trial #85 — hidden_size=64, 2 capas BiLSTM, "
        "conv1=8, conv2=64, kernel1=7, kernel2=3, lr=0.00153, "
        "dropout interno LSTM=0.30, ~200 000 parámetros entrenables.",
    ])
    para(doc,
        "El trial #85 se adoptó como modelo de producción reemplazando al #44. "
        "La decisión priorizó la honestidad metodológica: sus métricas se miden "
        "sobre los datos actuales, mientras que atribuir el 0.972 a la "
        "arquitectura del #44 (cuyo CV honesto nunca se midió) sería incorrecto. "
        "Ambas configuraciones resultan estadísticamente equivalentes en test "
        "(≈ 0.973 vs 0.975).")

    heading(doc, "7.10 Generalización por tipo de estrella", level=2)
    para(doc,
        "Antes de ampliar el dataset se verificó empíricamente si un modelo "
        "entrenado exclusivamente con estrellas tipo Sol es capaz de reconocer "
        "tránsitos alrededor de otros tipos espectrales. Se evaluó sobre 391 "
        "planetas confirmados de distintos anfitriones (sin binarias "
        "eclipsantes), plegando cada uno a su período conocido del catálogo.")
    para(doc, "Recall por tipo espectral:")
    bullets(doc, [
        "Gigantes: 94.8 % (n=58).",
        "F: 92 % (n=100).",
        "G (tipo de entrenamiento): 88 % (n=100).",
        "M (enanas rojas): 87.5 % (n=32).",
        "K (naranjas): 86 % (n=100).",
        "A: 100 % (n=1).",
    ])
    para(doc,
        "El rango es estrecho (86–95 %) y ningún tipo colapsa. El hallazgo clave "
        "es que, en todos los tipos, los planetas no detectados son "
        "sistemáticamente más pequeños y de tránsito menos profundo que los "
        "detectados (por ejemplo, radio medio 0.67 vs 1.58 R⊕ en enanas M). La "
        "limitación real del modelo es por tanto la detectabilidad "
        "(planetas pequeños, baja relación señal-ruido), no el tipo de estrella "
        "anfitriona. La morfología del tránsito aprendida en estrellas G se "
        "transfiere limpiamente a M, K, F y gigantes. Este resultado justificó "
        "eliminar el filtro estelar (sección 7.11).")

    heading(doc, "7.11 Ampliación a todos los tipos estelares", level=2)
    para(doc,
        "Se eliminó el filtro de tipo solar y se descargó el universo completo "
        "de estrellas anfitrionas confirmadas de Kepler. El resultado:")
    bullets(doc, [
        "Catálogo: 1973 estrellas anfitrionas por clase (positivos y "
        "negativos), Teff entre 2703 K y 9565 K.",
        "Curvas descargadas: 3896 de 3905 estrellas (99.8 %); las 9 restantes "
        "no ofrecen productos oficiales de Kepler legibles por lightkurve "
        "(solo productos comunitarios HLSP/IRIS).",
        "Conjunto plegado final: 4758 muestras (2741 positivos, 2017 "
        "negativos), casi el triple del dataset de Fase 1.",
    ])

    heading(doc, "7.12 Modelo final y comparación rigurosa", level=2)
    para(doc,
        "La configuración del trial #85 se reentrenó sobre el dataset ampliado "
        "de 4758 muestras (early stopping en época 23, ~8 minutos en CPU). "
        "Sobre su test set held-out de 730 muestras obtuvo AUC 0.9458 y recall "
        "de planetas 0.91. Este valor no es directamente comparable con los "
        "anteriores porque el test set es más grande y diverso (incluye tipos "
        "estelares nuevos y más FP KOIs).")
    para(doc,
        "Para responder honestamente si el modelo ampliado mejora al anterior, "
        "se evaluaron ambos modelos sobre el mismo conjunto de prueba, "
        "excluyendo toda muestra que el modelo antiguo hubiese visto en "
        "entrenamiento (525 curvas limpias, sin fuga de información para "
        "ninguno de los dos):")
    bullets(doc, [
        "AUC: 0.9352 (modelo 1959) → 0.9428 (modelo 4758).",
        "Recall de planetas: 0.9196 → 0.9228.",
        "Precisión de planetas: 0.8693 → 0.8858.",
    ])
    para(doc,
        "El modelo entrenado con el dataset ampliado supera al anterior en las "
        "tres métricas, incluso partiendo con desventaja (se le retiraron al "
        "modelo antiguo las muestras que le habrían dado ventaja por fuga). Las "
        "mejoras son modestas (recall +0.3 puntos, precisión +1.6, AUC +0.8), "
        "consistentes con la interpretación de que la arquitectura ya estaba "
        "cerca de su techo y que un salto mayor requeriría una nueva búsqueda "
        "Bayesiana sobre estos datos o la incorporación de tránsitos sintéticos "
        "(Capítulo 8). El modelo antiguo se conserva íntegro como respaldo "
        "versionado.")


def write_futuro(doc):
    chapter(doc, "Capítulo 8. Trabajo futuro")

    heading(doc, "8.1 Tier 2: mejoras de impacto medio-alto", level=2)
    para(doc, "Mejoras identificadas en la auditoría, ordenadas por impacto "
              "esperado. Se indica cuáles ya fueron abordadas:")
    bullets(doc, [
        "Inyección sintética con BATMAN: utilizar el paquete batman-package "
        "para inyectar tránsitos de parámetros físicos conocidos en estrellas "
        "no-KOI confirmadas. Genera positivos con etiqueta perfecta y cubre el "
        "régimen de planetas pequeños subrepresentado — precisamente el punto "
        "ciego identificado en la sección 7.10. Es la mejora pendiente de mayor "
        "prioridad. Impacto estimado: +0.02 a +0.05 AUC.",
        "Nueva búsqueda Optuna sobre el dataset ampliado (4758 muestras): la "
        "configuración actual (trial #85) fue optimizada sobre el dataset de "
        "1959 muestras. Una búsqueda fresca sobre los datos completos podría "
        "encontrar una arquitectura mejor adaptada a la mayor diversidad de "
        "tipos estelares. Impacto estimado: +0.01 a +0.03 AUC.",
        "KOI CANDIDATE como positivos adicionales: el filtro actual usa "
        "solo CONFIRMED. Incluir CANDIDATE (filtrando por koi_score) "
        "aumentaría el número de positivos disponibles. Impacto estimado: "
        "+0.01 a +0.03 AUC.",
        "[Descartada empíricamente] Características auxiliares enriquecidas "
        "(profundidad, SNR, asimetría): se probaron y no mejoran, por ser "
        "estadísticas globales que la Conv1D+BiLSTM ya extrae. Los rasgos con "
        "información nueva serían los derivados del período (log-período, "
        "duration/period ratio, profundidad odd/even), que requieren propagar "
        "el período hasta el dataset.",
        "Test-time augmentation y ensemble: promediar predicciones sobre "
        "múltiples shifts pequeños y combinar los top-5 modelos del CV. "
        "Impacto estimado: +0.01 a +0.02 AUC.",
        "Convoluciones dilatadas: agregar un bloque con dilation=1,2,4 en "
        "la rama global para capturar contexto largo. Impacto estimado: "
        "+0.01 a +0.02 sobre la vista local sola.",
        "Focal Loss o label smoothing: alternativas a BCEWithLogitsLoss "
        "que pueden ayudar con el desbalance y los samples difíciles "
        "(FP KOIs). Impacto estimado: +0.005 a +0.02 AUC.",
        "Filtro odd/even para EBs: comparar profundidades en órbitas pares "
        "vs impares; las binarias eclipsantes con componentes diferentes "
        "muestran asimetría que un planeta no tiene. Reduce FP del filtro "
        "EB actual.",
    ])

    heading(doc, "8.2 Tier 3: robustez, calibración e ingeniería", level=2)
    bullets(doc, [
        "Mixed precision training (torch.cuda.amp) y DataLoader con "
        "num_workers > 0: aproximadamente 2× speedup en GPU.",
        "Caché de arrays NumPy en lugar de CSV: actualmente cada época "
        "parsea 1778 archivos CSV con pandas. Convertir a un único "
        "folded_X.npy reduciría I/O en un factor de 10-20×.",
        "Calibración de probabilidades: temperature scaling (Guo et al., "
        "2017) y reliability diagram. Importante para usar las "
        "probabilidades del modelo como rankings de candidatos en la "
        "página de descubrimientos del dashboard.",
        "Tests unitarios para el pipeline crítico: fold_to_bins, "
        "normalize_robust, has_secondary_eclipse — actualmente sin "
        "cobertura de tests.",
        "Persistencia de configuración junto al modelo: el archivo "
        "best_model_cv.pth solo guarda state_dict; si cv_results.json se "
        "pierde, no se puede instanciar el modelo. Empaquetar ambos en "
        "un único checkpoint.",
        "ONNX export: permite usar el modelo desde C++, web (TF.js, ONNX "
        "Runtime) o servicios sin instalar PyTorch.",
        "Comparación contra baseline solo-BLS: cuantificar cuánto aporta "
        "el modelo neuronal sobre un umbral simple en la potencia BLS.",
        "Explicabilidad: integrated gradients o saliency maps para "
        "identificar qué bins disparan la decisión del modelo. Útil para "
        "validación científica de candidatos descubiertos.",
    ])

    heading(doc, "8.3 Roadmap: fases completadas y pendientes", level=2)

    bold_run(para(doc, ""), "Fase 1 — Optuna sobre dataset regenerado. COMPLETADA.").italic = False
    para(doc,
        "Se regeneró el dataset con la normalización corregida y se ejecutó la "
        "búsqueda Bayesiana. Materializó el trial #44 (Fase 1) y, tras la "
        "corrección multi-planeta, el trial #85 con AUC CV honesto de 0.9723 "
        "(secciones 7.5–7.9).")

    bold_run(para(doc, ""), "Fase 2 — Ampliación del dataset a todos los tipos estelares. COMPLETADA.").italic = False
    para(doc,
        "Verificada la generalización por tipo estelar (sección 7.10), se "
        "eliminó el filtro solar y se descargó el universo completo de "
        "anfitrionas confirmadas de Kepler: 4758 muestras plegadas. El modelo "
        "reentrenado supera al anterior en las tres métricas principales "
        "(sección 7.12).")

    bold_run(para(doc, ""), "Fase 3 — Inyección sintética y reentreno final. PENDIENTE.").italic = False
    para(doc, "Es el siguiente paso natural, dirigido al punto ciego "
              "identificado (planetas pequeños y de tránsito poco profundo):")
    bullets(doc, [
        "Implementar src/inject_synthetic.py utilizando batman-package "
        "(ya instalado como dependencia de TLS).",
        "Generar positivos sintéticos con parámetros físicos variados, "
        "especialmente en el régimen de planetas pequeños y órbitas largas.",
        "Reentrenar con el dataset extendido y, opcionalmente, correr una "
        "nueva búsqueda Optuna sobre los 4758+ muestras.",
        "Techo realista AUC: 0.95 a 0.97.",
    ])

    para(doc,
        "Como opción avanzada independiente, el pipeline soporta reemplazar BLS "
        "por TLS en el preprocesamiento batch de los positivos "
        "(preprocess_fold.py --mode bls --use-tls, idempotente y divisible en "
        "bloques), a un costo estimado mucho mayor de cómputo.")


def write_referencias(doc):
    chapter(doc, "Referencias bibliográficas")
    refs = [
        ("Berger, T. A., et al. (2020). The Gaia-Kepler Stellar Properties "
         "Catalog. II. Planet Radius Demographics as a Function of Stellar Mass "
         "and Age. The Astronomical Journal, 159(6), 280."),
        ("Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On "
         "Calibration of Modern Neural Networks. Proceedings of the 34th "
         "International Conference on Machine Learning (ICML), 70, 1321-1330."),
        ("Hippke, M., & Heller, R. (2019). Optimized transit detection "
         "algorithm to search for periodic transits of small planets. Astronomy "
         "& Astrophysics, 623, A39."),
        ("Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. "
         "Neural Computation, 9(8), 1735-1780."),
        ("Kingma, D. P., & Ba, J. (2014). Adam: A Method for Stochastic "
         "Optimization. arXiv preprint arXiv:1412.6980."),
        ("Kovács, G., Zucker, S., & Mazeh, T. (2002). A box-fitting algorithm "
         "in the search for periodic transits. Astronomy & Astrophysics, 391, "
         "369-377."),
        ("Mandel, K., & Agol, E. (2002). Analytic Light Curves for Planetary "
         "Transit Searches. The Astrophysical Journal, 580(2), L171-L175."),
        ("Mayor, M., & Queloz, D. (1995). A Jupiter-mass companion to a "
         "solar-type star. Nature, 378, 355-359."),
        ("Shallue, C. J., & Vanderburg, A. (2018). Identifying Exoplanets with "
         "Deep Learning: A Five-planet Resonant Chain around Kepler-80 and an "
         "Eighth Planet around Kepler-90. The Astronomical Journal, 155(2), 94."),
        ("Slawson, R. W., et al. (2011). Kepler Eclipsing Binary Stars. II. "
         "2165 Eclipsing Binaries in the Second Data Release. The Astronomical "
         "Journal, 142(5), 160."),
        ("Valizadegan, H., et al. (2022). ExoMiner: A Highly Accurate and "
         "Explainable Deep Learning Classifier That Validates 301 New "
         "Exoplanets. The Astrophysical Journal, 926(2), 120."),
    ]
    for r in refs:
        p = doc.add_paragraph(r)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Cm(-1.0)
        p.paragraph_format.left_indent = Cm(1.0)


def write_apendice(doc):
    chapter(doc, "Apéndice A. Estructura del repositorio")
    code(doc,
        "NewWorlds/\n"
        "├── src/\n"
        "│   ├── download.py            Descarga catálogos NEA + Vizier\n"
        "│   ├── preprocess.py          Limpieza de curvas (delega a pipeline.py)\n"
        "│   ├── pipeline.py            download_and_clean() — fuente única\n"
        "│   ├── preprocess_fold.py     Phase folding + binning + TLS/BLS\n"
        "│   ├── dataset.py             Dataset PyTorch curva cruda (Pipeline A)\n"
        "│   ├── dataset_fold.py        Dataset PyTorch dual-view (Pipeline B)\n"
        "│   ├── model.py               BiLSTM Pipeline A (descartado)\n"
        "│   ├── model_fold.py          Conv1D+BiLSTM dual-view (Pipeline B)\n"
        "│   ├── train.py               Training Pipeline A\n"
        "│   ├── train_fold.py          Training Pipeline B single-config\n"
        "│   ├── train_cv.py            Random search 4 params (legacy)\n"
        "│   ├── train_optuna.py        Bayesian search 10 params (actual)\n"
        "│   ├── predict.py             Inferencia con TLS sobre Kepler/TESS\n"
        "│   ├── predict_new_stars.py   Inferencia batch sobre nuevas\n"
        "│   ├── diagnose_errors.py     Análisis FN/FP cruzado con NEA\n"
        "│   └── seed.py                Reproducibilidad\n"
        "├── dashboard/                 Streamlit\n"
        "│   ├── app.py                 Resumen + métricas\n"
        "│   └── pages/                 1_Curvas 2_Evaluacion 3_Inspeccion 4_Descubrimientos\n"
        "├── data/\n"
        "│   ├── raw/                   labels_positive.csv, labels_negative.csv\n"
        "│   ├── processed/             KIC_<id>_label{0,1}.csv (~65k pts cada uno)\n"
        "│   ├── folded/                KIC_<id>_label{0,1}.csv (200 bins)\n"
        "│   └── folded_local/          KIC_<id>_label{0,1}.csv (61 bins)\n"
        "├── models/                    *.pth, *.json, *.png, *.db\n"
        "├── results/                   predictions.png, error_analysis.json\n"
        "├── docs/                      Documentación (este archivo)\n"
        "├── notebooks/                 Exploraciones Jupyter\n"
        "├── requirements.txt           Dependencias pip\n"
        "└── CLAUDE.md                  Guía para el asistente AI")


def write_apendice_commits(doc):
    chapter(doc, "Apéndice B. Bitácora de commits (rama experimental)")
    commits = [
        ("a7e0974", "experimental: hierarchical period search, EB filter, "
         "discovery page, 1778-sample retrain"),
        ("1031d0f", "experimental: scale to 1000/class + FP KOIs as negatives"),
        ("64647b4", "Add shape feature, EB catalog filter, training progress"),
        ("14c11bc", "Add --mode bls to preprocess_fold"),
        ("2423c94", "Replace BLS with astropy SNR-BLS for inference"),
        ("5475a8b", "Expand dataset to 500 stars, fix fold pipeline"),
        ("454ec2a", "Add dashboard, CV training pipeline"),
        ("105c532", "Add source code, notebooks, data and project setup"),
    ]
    para(doc, "Commits previos a la sesión de mejoras documentada en este "
              "informe:")
    for h, msg in commits:
        p = doc.add_paragraph()
        r = p.add_run(h + "  ")
        r.font.name = "Consolas"
        r.font.size = Pt(9)
        r.bold = True
        r2 = p.add_run(msg)
        r2.font.size = Pt(10)

    para(doc, "")
    para(doc, "Commits introducidos durante la sesión documentada en este "
              "informe (rama experimental, desde a7e0974):")
    new_commits = [
        ("9bcd211", "Tier 1 fixes: GroupKFold, asymmetric clipping, seeding, "
         "pipeline dedup, diagnose_errors, history sync"),
        ("c49d235", "Tier 1.1: Local + Global view (Astronet-style dual branch)"),
        ("e402b75", "Fix: apply normalize_robust AFTER folding "
         "(train/inference were inconsistent)"),
        ("fa448b7", "Tier 1.8: Optuna Bayesian search replacing random search"),
        ("012f6dc", "Tier 2.8: TLS for inference (real Transit Least Squares)"),
        ("0ac47b7", "Add --use-tls and --limit flags to preprocess_fold.py "
         "for batch TLS"),
    ]
    for h, msg in new_commits:
        p = doc.add_paragraph()
        r = p.add_run(h + "  ")
        r.font.name = "Consolas"
        r.font.size = Pt(9)
        r.bold = True
        r2 = p.add_run(msg)
        r2.font.size = Pt(10)

    para(doc, "")
    para(doc, "Segunda tanda de trabajo (rediseño del dataset, posterior a la "
              "auditoría inicial):")
    later_commits = [
        ("cca520e", "Add thesis-style project document + preprocess robustness"),
        ("782da30", "Fase 1 finalizada: AUC test 0.9896 con Trial #44 de Optuna"),
        ("b7fabdf", "Publica proyecto completo + fix multi-planeta "
         "(678->983 positivos)"),
        ("3102733", "Multi-planeta en inferencia + fix tqdm/TESS/dual-view"),
        ("5037e79", "Adopta Trial #85 de la búsqueda Optuna honesta "
         "(dataset multi-planeta, CV real 0.9723)"),
        ("dcf9988", "Test de generalización por tipo de estrella "
         "(recall 86-95 % en F/G/K/M/gigantes)"),
    ]
    for h, msg in later_commits:
        p = doc.add_paragraph()
        r = p.add_run(h + "  ")
        r.font.name = "Consolas"
        r.font.size = Pt(9)
        r.bold = True
        r2 = p.add_run(msg)
        r2.font.size = Pt(10)

    para(doc, "")
    para(doc, "Trabajo en curso (sin commitear al momento de esta revisión del "
              "documento): ampliación del catálogo a todos los tipos estelares "
              "con filtro EB sobre FP KOIs, descarga de 3896 curvas, replegado a "
              "4758 muestras, corrección del cruce por KOI en diagnose_errors.py, "
              "y reentreno del trial #85 sobre el dataset ampliado.")


def write_glosario(doc):
    chapter(doc, "Apéndice C. Glosario de términos")
    entries = [
        ("AUC (Area Under Curve)",
         "Área bajo la curva ROC. Métrica de discriminación que mide la "
         "probabilidad de que el modelo asigne mayor score a un positivo "
         "aleatorio que a un negativo aleatorio."),
        ("Bin",
         "Cubo discreto en el eje de fase. La curva plegada se discretiza "
         "en N bins (200 para la vista global, 61 para la local) y en cada "
         "bin se calcula la mediana o media de los puntos crudos que caen "
         "en ese intervalo."),
        ("BLS (Box Least Squares)",
         "Algoritmo para detección de tránsitos periódicos basado en ajuste "
         "de función de caja sobre una grilla densa de períodos. Rápido pero "
         "ignora el limb darkening."),
        ("BJD (Barycentric Julian Date)",
         "Fecha juliana corregida al baricentro del sistema solar. Sistema "
         "estándar para reportar tiempos en estudios planetarios."),
        ("CV (Cross-Validation)",
         "Validación cruzada k-fold: el dataset se divide en k partes, se "
         "entrena con k-1 y se valida con la restante, repitiendo k veces. "
         "Reduce la varianza de la métrica reportada."),
        ("EB (Eclipsing Binary)",
         "Binaria eclipsante. Sistema de dos estrellas orbitando entre sí "
         "donde una eclipsa periódicamente a la otra, produciendo señales "
         "similares a tránsitos planetarios pero típicamente más profundas."),
        ("FP KOI (False Positive Kepler Object of Interest)",
         "Candidato KOI cuya disposición final fue 'falso positivo' tras "
         "investigación adicional. Constituye el tipo de negativo más "
         "informativo para entrenar el clasificador."),
        ("KIC (Kepler Input Catalog)",
         "Identificador numérico único de cada estrella del campo Kepler. "
         "Ejemplo: KIC 10963065."),
        ("KOI (Kepler Object of Interest)",
         "Estrella catalogada por la pipeline DR25 de Kepler por mostrar "
         "alguna señal de tránsito. Cada KOI tiene una disposición: "
         "CONFIRMED, CANDIDATE o FALSE POSITIVE."),
        ("NEA (NASA Exoplanet Archive)",
         "Repositorio público de la NASA con catálogos de exoplanetas "
         "confirmados, candidatos KOI, parámetros estelares y planetarios. "
         "Accesible via TAP."),
        ("Phase folding",
         "Operación que pliega una serie temporal periódica al período "
         "candidato, transformando el eje tiempo en eje fase ∈ [-0.5, 0.5)."),
        ("SDE (Signal Detection Efficiency)",
         "Métrica de TLS análoga a la potencia de BLS. Cuantifica qué tan "
         "estadísticamente significativo es el ajuste del template al "
         "período candidato."),
        ("TIC (TESS Input Catalog)",
         "Identificador equivalente al KIC pero para la misión TESS. Ejemplo: "
         "TIC 150428135."),
        ("TLS (Transit Least Squares)",
         "Algoritmo de detección de tránsitos basado en plantillas Mandel-"
         "Agol con limb darkening. Más preciso que BLS para planetas chicos, "
         "pero ~100× más lento."),
        ("T0 (Tiempo del primer tránsito)",
         "Instante de referencia (en BJD) en el que el planeta cruza el "
         "centro del disco estelar. Necesario para plegar la curva en fase "
         "centrada en el tránsito."),
    ]
    for term, defn in entries:
        p = doc.add_paragraph()
        r = p.add_run(term + ". ")
        r.bold = True
        p.add_run(defn)


# ============================================================================
# MAIN
# ============================================================================

def main():
    doc = setup_document()
    add_title_page(doc)
    write_resumen(doc)
    write_intro(doc)
    write_marco(doc)
    write_datos(doc)
    write_pipeline(doc)
    write_modelo(doc)
    write_mejoras(doc)
    write_estado(doc)
    write_futuro(doc)
    write_referencias(doc)
    write_apendice(doc)
    write_apendice_commits(doc)
    write_glosario(doc)
    doc.save(OUT_PATH)
    print(f"Documento generado: {OUT_PATH}")
    print(f"Tamaño: {os.path.getsize(OUT_PATH) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
