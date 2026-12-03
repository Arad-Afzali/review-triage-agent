"""Spanish: the word lists the gate and the two escalation rules read.

Written on 28 Oct on an earlier dataset; the skincare words were added on
1 Dec while reading the Spanish reviews in data/spanish_eval.jsonl, so that set
is where these lists were written, not a test of them. Not yet checked by a
native speaker. Accents are optional throughout ([oó], [ií]):
reviewers drop them ("aplicacion", "dias").
"""

# ---------------------------------------------------------------------------
# The gate: fault language
# ---------------------------------------------------------------------------
# "roto" is not followed by "los cuernos": "nos hemos roto los cuernos" is
# "I tried really hard". "falla" is not after "no" or "nunca" ("nunca falla"
# is praise). Battery swelling ("se me infló") is a fault, not a reaction.
FAULT_PATTERNS: tuple[str, ...] = (
    r"\b(?:ya )?no (?:me |le )?funciona(?:ba|n)?\b",
    r"\bdej[oó] de (?:funcionar|cargar|encender|vibrar|girar|responder)\b",
    r"\bno (?:se )?(?:enciende|carga|prende|arranca|conecta|vibra|gira)\b",
    r"\bno (?:consigo|consegu[ií]|hay manera de|hay forma de) (?:cargar|encender)",
    r"\brot[oa]s?\b(?! los cuernos)",
    r"\bse (?:me |le )?(?:ha |hab[ií]a |hubiera )?(?:rompi[oó]|roto|rompe)\b",
    r"\bdefectuos[oa]s?\b",
    r"\baveri(?:a|ado|ada|ó)\b|\baver[ií]as?\b",
    r"\bse (?:descompone|descompuso|estropea|estrope[oó])\b|\bestropead[oa]\b",
    r"(?<!no )(?<!nunca )\bfall(?:a|an|aba|[oó])\b",
    r"\bmal funcionamiento\b",
    r"\bse (?:muri[oó]|apag[oó] sol[oa])\b|\b(?:est[aá]|qued[oó]) muert[oa]\b|\bcompletamente muert[oa]\b",
    r"\bbater[ií]a\b.{0,25}\b(?:no dura|muri[oó]|se agot[oó]|no carga|hinch\w*|infl\w*)",
    r"\bse (?:me |le )?infl[oó]\b",
    r"\bagrietad[oa]\b|\bse (?:agriet[oó]|raj[oó]|parti[oó])\b|\bgrietas?\b",
    r"\bgotea\b|\bpierde (?:agua|l[ií]quido)\b",
    r"\bno responde\b",
    # Added 30 Nov with the English additions, from the even-numbered refund
    # claims of data/generated_reviews.csv only.
    r"\bdej[oó] de (?:calentar|hervir|sonar|emparejar|conectar|aspirar|soplar)\b",
    r"\b(?:huele|oli[oó]|olor) a quemado\b",
    r"\bse (?:atasc[oó]|atasca|bloque[oó]|traba|trab[oó])\b|\batascad[oa]\b",
    # Skincare: the faulty-unit kinds in LABEL_RULEBOOK.md section 1.
    r"\b(?:dosificador|bomba|v[aá]lvula)\b.{0,30}\bno (?:funciona|sale|baja|bombea)\b|\bno sale nada\b",
    r"\baplastad[oa]\b|\babollad[oa]\b|\bhech[oa] (?:pedazos|añicos|trizas)\b|\bderramad[oa]\b|\bse (?:ha )?derram[oó]\b",
    r"\bsin (?:el )?precinto\b|\bprecinto\b.{0,25}\b(?:rot[oa]|abiert[oa]|falta)\b"
    r"|\bya (?:la |lo )?(?:hab[ií]a|hab[ií]an|han) abierto\b",
    r"\brancio\b|\bmoho\b|\bse hab[ií]a (?:separado|estropeado)\b|\bseparad[oa]\b"
    r"|\b(?:huele|ol[ií]a|olor)\b.{0,15}\b(?:mal|raro|agrio|a rancio|a podrido)\b",
    r"\bcaducad[oa]\b|\b(?:ya )?hab[ií]a caducado\b|\bfecha de caducidad\b.{0,30}\b(?:pasad|vencid|cerca)",
)

# ---------------------------------------------------------------------------
# The defect report: what kind of fault
# ---------------------------------------------------------------------------
# The same names as in English, so a fault is counted once in either language.
FAULT_TYPES: dict[str, str] = {
    "battery or charging": r"\bbater[ií]as?\b|\b(?:re)?carg(?:a|ar|ador|aba|ó)\b",
    "stopped working": r"\bdej[oó] de\b|\bno (?:me |le )?funciona(?:ba|n)?\b|\bno (?:se )?(?:enciende|prende|arranca|responde)\b"
    r"|\bmuert[oa]\b|\bse muri[oó]\b|\bmal funcionamiento\b",
    "physical damage": r"\brot[oa]s?\b|\brompi[oó]\b|\bagrietad[oa]\b|\bgrietas?\b|\bse (?:raj[oó]|parti[oó]|despeg[oó])\b",
    "packaging": r"\bdosificador\b|\bbomba\b|\bprecinto\b|\btapa\b|\b(?:bote|frasco|tarro|tubo)\b.{0,30}"
    r"\b(?:rot[oa]|agrietad[oa]|aplastad[oa]|gotea)\b",
    "spoiled or expired": r"\brancio\b|\bagri[oa]\b|\bseparad[oa]\b|\bestropead[oa]\b|\bcaduc[a-z]*\b",
    "leak, water or rust": r"\bgotea\b|\bagua\b|\b[oó]xido\b|\boxidad[oa]\b|\bmoho\b",
    "app or connection": r"\bapp\b|\baplicaci[oó]n\b|\bbluetooth\b|\bconect[a-záó]*\b|\bsincroniz[a-z]*\b",
    "harm to the user": r"\bdescargas? el[eé]ctricas?\b|\bquem[a-záó]*\b|\bsarpullido\b|\bdolor\b|\bduele\b|\bdoli[oó]\b"
    r"|\bbrotes?\b|\btrag[oó]\b|\bhinchad[oa]s?\b|\burticaria\b|\bronchas\b",
}

# ---------------------------------------------------------------------------
# The adverse-effect rule
# ---------------------------------------------------------------------------
# "descarga" alone is also downloading the app or the battery running down, so
# only electric ones count. "toques" with "da" counts even negated: "dicen que
# no da toques, pero..." is a shock complaint. Bleeding is
# not after "de" ("ya han dejado de sangrar las encías" is praise), and the
# electrocution forms are Spanish only, so an English "electrocution" is left to
# the English list.
ADVERSE_PATTERNS: tuple[str, ...] = (
    r"\bampollas?\b",
    r"(?<!de )\bsangr(?:[oó]|aba|ado|ando|ar)\b",
    r"\bme cort[oó]\b",
    r"\bdescargas? el[eé]ctricas?\b",
    r"\b(?:da|dan|daba|dio|me da|me dio) (?:un |una |unos )?(?:toques?|calambres?|descargas?)\b",
    r"\bcalambres?\b",
    r"\btoques? (?:el[eé]ctricos?|intensos?|fuertes?)\b",
    r"\belectrocut(?:ad[oa]|[oó])\b|\belectrocuci[oó]n\b",
    r"\bsobrecalent\w*|\bse calienta (?:demasiado|much[ií]simo)\b",
    r"\bexplot\w*|\bse incendi\w*|\bech[oó] (?:humo|chispas)\b|\bpeligro de incendio\b",
    r"\burticaria\b|\bsarpullido\b",
    r"\b(?:ojos|p[aá]rpados|labios|cara)\b.{0,20}\bhinchad[oa]s?\b|\bse me (?:hincharon|hinch[oó])\b|\bantihistam[ií]nicos?\b",
    r"\bme (?:dio|da|provoc[oó]|caus[oó]) (?:un |una )?(?:dolor de cabeza|migraña|mareos?|n[aá]useas?)\b",
    r"\bentumecid[oa]\b|\bentumecimiento\b",
)

# The wider net, kept only when the clause before holds no negator or hedge:
# pain, irritation, a breakout after use. These are everywhere in praise too
# ("sin dolor", "me quitó del todo las irritaciones", "dejan de doler"). A breakout
# is past tense only: "a veces me salen granitos" is the reviewer's skin,
# not the device; irritated skin needs a verb, so Portuguese "pele irritada"
# does not count.
ADVERSE_LOOSE_PATTERNS: tuple[str, ...] = (
    r"\bquemaduras?\b|\bme (?:ha )?quem(?:[oó]|ado|a)\b(?! (?:la nariz|las orejas|los hombros|la espalda))"
    r"|\bquem(?:[oó]|a) (?:la|mi) piel\b",
    r"\breacci[oó]n al[eé]rgica\b|\balergia\b",
    r"\b(?:fui|tuve que ir|ir) (?:al|a la) (?:m[eé]dic[oa]|dermat[oó]log[oa]|farmacia|urgencias)\b",
    r"\bme (?:duele|dol[ií]a|doli[oó]|ha dolido)\b|\bduele\b|\bdoler\b|\bdolor(?:es)?\b|\bdoloros[oa]\b",
    r"\birritaci(?:[oó]n|ones)\b|\b(?:qued[oó]|dej[oó]|est[aá]) (?:muy |bastante |un poco )?irritad[oa]\b|\bme irrit[oóa]\b"
    r"|\benrojecid[oa]\b|\brojeces\b",
    r"\bescozor\b|\bpicor\b|\bardor\b|\bme (?:pica|arde|ard[ií]a)\b",
    r"\bme (?:ha |han )?(?:salido|empez[oó] a salir|comenz[oó] a salir|salieron)\b.{0,20}"
    r"\b(?:granos|granitos|acn[eé]|brotes|ronchas)\b",
)
# What, in the clause before a loose match, turns it into praise, a worry, or
# how things were before the device ("fuera dolor", "habitualmente mi acné",
# "siempre tenía problemas con las irritaciones").
ADVERSE_NEGATOR = (
    r"\b(?:no|sin|nunca|nada|ni|ning[uú]n[oa]?|menos|evit\w*|previene|reduc\w+|alivi\w+|calm\w+|quit\w+"
    r"|elimin\w+|control\w+|mejor\w*|dej(?:a|an|[oó]|aron|ar) de|fuera|miedo|por si|podr[ií]a|puede que"
    r"|quiz[aá]s?|tal vez|otr[oa]s?|anterior|antigu[oa]|antes|habitualmente|normalmente|siempre ten[ií]a|cero|rastro)\b"
)
# What, right after a loose match, says it was nothing, is gone, or is normal.
ADVERSE_MITIGATED = (
    r"^.{0,50}?(?:\bno (?:me )?(?:duele|doli[oó]|dol[ií]a)|\bnada (?:grave|serio|doloroso|molesto)"
    r"|\bno (?:es|fue|era) (?:tan |muy |nada )?(?:grave|doloroso|molesto|fuerte)"
    r"|\best[aá]n? controlad|\bdesaparec|\bes normal)"
)
# Where one clause ends, for reading the clause before a loose match.
CLAUSE_BREAK = r"[.!?;\n]|\b(?:pero|aunque|sin embargo)\b"

# ---------------------------------------------------------------------------
# The repeat-failure rule
# ---------------------------------------------------------------------------
# As in English, a repeat marker and a failure together: "es el segundo
# producto" alone is a loyal customer.
REPEAT_FAIL = (
    r"(?:no funciona|dej[oó] de funcionar|se (?:me |le )?rompi[oó]|rot[oa]|se (?:descompone|estropea|estrope[oó])"
    r"|falla|lo mismo|el mismo (?:problema|fallo|defecto)|rancio|agri[oa]|separad[oa]|aguad[oa]|moho"
    r"|huele[n]? (?:mal|raro|distinto)|ol[ií]an? (?:mal|raro|distinto)|distint[oa]s?)"
)
REPEAT_PATTERNS: tuple[str, ...] = (
    r"\b(?:me )?(?:lo |la )?(?:cambiaron|sustituyeron|reemplazaron)\b.{0,60}\b(?:de nuevo|otra vez|tambi[eé]n|igual)\b.{0,40}"
    + REPEAT_FAIL,
    r"\b(?:segund[oa]|tercer[oa]?) (?:producto|aparato|dispositivo|cepillo|unidad)\b.{0,60}" + REPEAT_FAIL,
    r"\b(?:el|la) (?:nuev[oa]|de reemplazo|de sustituci[oó]n)\b.{0,60}\b(?:tambi[eé]n|de nuevo|otra vez)\b.{0,30}"
    + REPEAT_FAIL,
    r"\bya (?:es|van) (?:el|la|mi) (?:tercer[oa]?|cuart[oa])\b",
    r"\b(?:segund[oa]|tercer[oa]?) (?:bote|frasco|tarro|tubo|crema|s[eé]rum)\b.{0,60}" + REPEAT_FAIL,
    r"\b(?:dos|tres|[uú]ltimos dos|dos [uú]ltimos) (?:botes|frascos|tarros|tubos)\b.{0,60}" + REPEAT_FAIL,
    r"\bmal lote\b|\blote (?:defectuoso|malo)\b|\b(?:han )?cambiado la (?:f[oó]rmula|receta)\b",
)
