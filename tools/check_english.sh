#!/usr/bin/env bash
#
# Fails if Spanish appears anywhere except README.es.md.
#
# This exists because the claim it enforces was made, and was false. Commit
# eec72a2 -- "docs: finish the English pass; nothing but README.es.md is Spanish
# now" -- left 22 Spanish lines in .github/workflows/ci.yml, 29 in
# CMakeLists.txt, and printed strings in bench/bench.cpp and four other files:
# the job names on the Actions tab and the benchmark's own output, which are
# among the first things anybody sees. Sixty-four lines in fifteen files.
#
# The lesson is the one .github/workflows/ci.yml already states about
# .clang-format: a standard nobody enforces is worse than no standard, because
# it claims something the tree does not meet. So the claim became a test.
#
# Three things about how it is written, each of which was a false positive
# first:
#
#   LC_ALL. Without a UTF-8 locale, grep matches the character class byte by
#   byte, and every accented Spanish letter shares its lead byte 0xC3 with the
#   multiplication sign and the superscripts the documentation is full of. The
#   first version of this flagged "1.78x" and "4096^3".
#
#   -I. git ls-files includes 23 binary fixtures and the MNIST subset. Random
#   bytes match any word list; skipping binaries takes the hit count from 73
#   to 64.
#
#   No "sin". It is a Spanish preposition and it is also std::sin, which this
#   engine calls in the positional encoding and in two tests.
#
# The list is function words and a few nouns, not a language model: words that
# exist in both languages (real, final, error, total, no, red, data, model) are
# left out on purpose. It catches prose. It does not catch a short label like
# "// 1. Datos", and it is not meant to -- what it protects against is a
# paragraph of Spanish comment sliding back in.
#
# Usage: tools/check_english.sh

set -euo pipefail
export LC_ALL=C.UTF-8

# README.es.md is the point of the exercise. README.md links to it by name, in
# Spanish, and that line is deliberate.
#
# This file excludes itself, and that is not laziness: the word list below is
# Spanish by construction, so a check that scanned itself would always fail. It
# already did. The list was moved out of .github/workflows/ci.yml precisely to
# stop it matching itself there, and landed in a tracked file with the same
# problem -- which passed locally, because the script was still untracked when it
# was tested and `git ls-files` only lists what is committed. Committing it was
# what broke it.
readonly EXCLUDE='^(README\.es\.md|tools/check_english\.sh)$'
readonly ALLOW='README\.md:[0-9]+:\*\[Versión en español\]'

# Two groups. The first is function words, which cannot appear in English prose
# by accident. The second is content words, and it exists because the first was
# not enough: "LayerNorm deja media 0", "gradient of LayerNorm respecto a gamma"
# and "desviacion maxima" all survived the original list and were printed by the
# test suite for weeks, because a short label has no function words in it. Every
# entry below was added after being found, not guessed at.
#
# The second group is now much longer than the first, and that is the lesson.
# This script passed for weeks while `./cpp_ai_engine` printed "Matriz A (2x3)",
# "Producto Hadamard" and "Funciones de Activacion", `bench` printed "suma" and
# "producto", and the test suite printed "PyTorch: capa densa" and "Sequential
# propaga eval() a sus capas" -- 41 lines in 10 files, including a thrown
# exception message in src/nn.cpp. It is the same failure as the one this file
# was written to prevent, and the same one the install rules had: a check that
# approximates the surface instead of exercising it.
#
# The surface here is *string literals*, because that is where the labels are,
# and prose scanning cannot see a two-word label. The way to find them is not to
# guess more words, it is to read them all -- there are about 1200 and it takes
# one command:
#
#   git ls-files '*.cpp' '*.hpp' '*.cu' | xargs grep -ohE '"([^"\\]|\\.)*"' \
#     | sort -u | less
#
# Re-run that after any batch of new user-facing strings. Everything added below
# came out of it.
#
# It has now come up short seven times: the last batch, the tail of the list below,
# was "Persistencia", "Exactitud" and some twenty more that the examples and the
# tests had been printing all along. The first six: After the forty-one lines it missed at
# first: a test named "im2col es identical bit for bit", a struct comment reading
# "true si es el conjunto completo", a fixture path "directorio_inexistente", a
# section called "bloque Transformer completo", and an echo in
# tools/download_mnist.sh. The last two were found by the words added for the
# three before them, which is the only encouraging thing about the list.
#
# A blocklist leaks by construction, and the two-letter cases -- "es", "si" --
# cannot be added at all: they would flag every English word list in this
# repository, including this one.
#
# The check that would not leak is the inverse -- every word in a user-visible
# string has to be in an English dictionary -- and that needs a dictionary, which
# needs a dependency this project does not have and will not add for a lint. So
# the honest position is that this catches prose and most labels, has missed six
# things, and the dump command above is the part to trust.
#
# Deliberately absent: "matrices", "doses" and "token" are English words, and
# "precision" is both -- an earlier version of this list flagged "mixed
# precision".
readonly WORDS='[áéíóúñÁÉÍÓÚÑ¿¡]|\b(que|para|porque|cuando|donde|esto|esta|estos|estas|los|las|del|una|unos|unas|con|por|pero|como|desde|hasta|entre|sobre|cada|todo|toda|todos|todas|otro|otra|aunque|entonces|siempre|nunca|entrada|salida|fichero|ficheros|cadena|cadenas|pruebas|compilar|ejecutar|configurar|instalar|memoria|hilos|puntero|valores|datos|modelo|entrenamiento|dispositivo|convoluciones|iteracion|inferencia|resultados|ejemplos|calculo|tambien|ademas|despues|verificar|comprobar|devuelve|deja|dejan|varianza|respecto|desviacion|maxima|minima|codificacion|codificaciones|posicional|parecidas|iguales|distintos|distinta|senal|reducir|concatenar|consigo|misma|mismo|cambia|cambian|queda|quedan|falla|fallan|primera|segunda|ultima|matriz|suma|resta|producto|capa|capas|peso|pesos|funcion|funciones|creacion|inspeccion|fila|filas|columna|columnas|esperado|esperada|elemento|elementos|multiplicacion|activacion|derivacion|automatica|escalar|dimensiones|reconfigurar|pasadas|guardado|guardados|atencion|aprendidos|densa|epoca|epocas|muestras|perdida|entrenando|cargando|tamano|numero|indexacion|propaga|rechaza|permite|escritura|adelante|atras|nulas|cabeza|inicializar|acumula|repetido|conjunto|completo|subconjunto|directorio|inexistente|existente|escalares|parametros|resumen|persistencia|exactitud|etiqueta|entrenable|forma|usa|encontrado|solapado|explicito|cabezas|bloque|grafo|promedio|referencia|estable|determinista|recorte|planificadores|verificacion|numerica|calienta|reserva|espejos|nada|alineado|caso|degenerado|construyendo|rapido|techo|cero)\b'

hits=$(git ls-files | grep -vE "$EXCLUDE" | xargs grep -IinE "$WORDS" 2>/dev/null \
       | grep -vE "$ALLOW" || true)

if [ -n "$hits" ]; then
    echo "Spanish found outside README.es.md:"
    echo
    echo "$hits"
    echo
    echo "$(echo "$hits" | wc -l) line(s). Translate them, or extend ALLOW above"
    echo "with a reason if the Spanish is deliberate."
    exit 1
fi

echo "English everywhere except README.es.md."
