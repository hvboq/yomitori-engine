package li.joye.yakuyomi.engine

/** A response is usable only if every requested ID occurs exactly once with usable target text. */
internal object TranslationResponseParser {
    private val marker = Regex("""<\|(\d+)\|>""")
    private val corruptedLineStartMarker =
        Regex("""(?m)^([\t ]*)(?:<([^\s<>\d])\|([1-9]\d*)\|>|<\|([1-9]\d*)\|\|>|<\|\|([1-9]\d*)\|\|>)""")
    private val fenced = Regex("""```(?i:text|plaintext|plain|txt|md|markdown)?[\t ]*\r?\n([\s\S]*?)\r?\n[\t ]*```""")
    private val fenceLine = Regex("""(?m)^[\t ]*```""")
    private val reasoningBlocks = listOf(
        "<think>" to "</think>",
        "<thought>" to "</thought>",
        "<|thought|>" to "<|thought|>",
    )

    fun parse(raw: String, count: Int): List<String> {
        require(count > 0) { "Expected a positive translation count" }
        var text = raw.removePrefix("\uFEFF").trim()
        // Only a leading reasoning block is metadata. Never silently delete text inside a region.
        val matchedReasoning = reasoningBlocks.firstOrNull { (open, _) -> text.startsWith(open) }
        if (matchedReasoning != null) {
            val (open, close) = matchedReasoning
            val end = text.indexOf(close, startIndex = open.length)
            require(end >= open.length && open !in text.substring(open.length, end)) { "Invalid reasoning block" }
            text = text.substring(end + close.length).trim()
        }
        for ((open, close) in reasoningBlocks) {
            require(open !in text && close !in text) { "Incomplete reasoning block" }
        }
        // Some compatible models wrap otherwise valid translations. Remove one whole wrapper only;
        // prefixes, multiple fences and partial fences still fail exact-ID validation below.
        text = fenced.matchEntire(text)?.groupValues?.get(1)?.trim() ?: text
        require(!fenceLine.containsMatchIn(text)) { "Unexpected code fence" }
        if (text.length >= 13 &&
            text.startsWith("<code>", ignoreCase = true) &&
            text.endsWith("</code>", ignoreCase = true)
        ) {
            val inner = text.substring(6, text.length - 7).trim()
            if (!inner.contains("<code", ignoreCase = true) && !inner.contains("</code>", ignoreCase = true)) {
                text = inner
            }
        }
        require(!text.contains("<code", ignoreCase = true)) { "Unexpected code tag" }
        var matches = marker.findAll(text).toList()
        if (matches.size < count && corruptedLineStartMarker.containsMatchIn(text)) {
            val claimedIds = HashSet<Int>(matches.size)
            for (match in matches) {
                val id = match.groupValues[1].toIntOrNull()
                if (id != null && id.toString() == match.groupValues[1] && id in 1..count) {
                    claimedIds.add(id)
                }
            }
            val repairedIds = HashSet<Int>()
            var repairValid = claimedIds.size == matches.size
            val repairedText = corruptedLineStartMarker.replace(text) { m ->
                val rawId = m.groupValues[3].ifEmpty { m.groupValues[4] }.ifEmpty { m.groupValues[5] }
                val id = rawId.toIntOrNull()
                if (repairValid && id != null && id in 1..count && id !in claimedIds && repairedIds.add(id)) {
                    "${m.groupValues[1]}<|$id|>"
                } else {
                    repairValid = false
                    m.value
                }
            }
            if (repairValid && claimedIds.size + repairedIds.size == count) {
                text = repairedText
                matches = marker.findAll(text).toList()
            }
        }
        require(matches.size == count) { "Expected $count translations, received ${matches.size}" }
        require(matches.isNotEmpty() && text.substring(0, matches.first().range.first).isBlank()) {
            "Unexpected text before translation IDs"
        }
        val values = mutableMapOf<Int, String>()
        matches.forEachIndexed { index, match ->
            val id = match.groupValues[1].toIntOrNull()
            require(id != null && id.toString() == match.groupValues[1] && id in 1..count && id !in values) {
                "Invalid or duplicate translation ID"
            }
            val end = matches.getOrNull(index + 1)?.range?.first ?: text.length
            val value = text.substring(match.range.last + 1, end).trim()
            require(value.hasTranslationContent() && "<|" !in value && "|>" !in value) {
                "Empty translation or malformed ID"
            }
            values[id] = value
        }
        return (1..count).map { values.getValue(it) }
    }
}
