double parseLlamaBench(String source) {
  final rows = <double>[];
  final rowPattern = RegExp(r'\btg\d+\s*\|\s*([0-9]+(?:\.[0-9]+)?)');
  for (final match in rowPattern.allMatches(source)) {
    final value = double.tryParse(match.group(1) ?? '');
    if (value != null) rows.add(value);
  }
  if (rows.isEmpty) {
    final plain = RegExp(r'([0-9]+(?:\.[0-9]+)?)\s*t/s').firstMatch(source);
    final value = double.tryParse(plain?.group(1) ?? '');
    if (value != null) rows.add(value);
  }
  if (rows.isEmpty) {
    throw const FormatException('aucune mesure llama-bench');
  }
  return rows.last;
}
