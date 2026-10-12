#!/usr/bin/env node
// Statusline per Claude Code.
// Riceve su stdin il JSON della sessione, stampa una riga con:
//   modello  |  barra colorata uso contesto  |  percentuale  |  token/contesto
// Colori ANSI per leggibilità (verde/giallo/rosso in base al riempimento).

const BAR_WIDTH = 20;

// --- Codici colore ANSI ---
const C = {
  reset: '\x1b[0m',
  bold: '\x1b[1m',
  cyan: '\x1b[36m',
  green: '\x1b[32m',
  yellow: '\x1b[33m',
  red: '\x1b[31m',
  gray: '\x1b[90m',
};

function fmt(n) {
  // 53174 -> "53.2k", 1500000 -> "1.5M"
  if (n >= 1000000) return (n / 1000000).toFixed(1) + 'M';
  if (n >= 1000) return (n / 1000).toFixed(1) + 'k';
  return String(n);
}

function fmtRemaining(resetsAt) {
  // resetsAt: epoch seconds -> "2h13m" / "45m" fino al reset
  if (!resetsAt) return null;
  const deltaSec = Math.max(0, resetsAt - Math.floor(Date.now() / 1000));
  const h = Math.floor(deltaSec / 3600);
  const m = Math.floor((deltaSec % 3600) / 60);
  if (h > 0) return `${h}h${String(m).padStart(2, '0')}m`;
  return `${m}m`;
}

function rateLimitPart(label, rl) {
  if (!rl || rl.used_percentage == null) return null;
  const pct = Math.min(100, Math.round(rl.used_percentage));
  const color = pct >= 90 ? C.red : pct >= 70 ? C.yellow : C.green;
  const remaining = fmtRemaining(rl.resets_at);
  const resetStr = remaining ? ` ${C.gray}(reset ${remaining})${C.reset}` : '';
  return `${C.gray}${label}:${C.reset}${color}${pct}%${C.reset}${resetStr}`;
}

function main(input) {
  let data = {};
  try { data = JSON.parse(input); } catch { /* input non valido */ }

  const model = (data.model && data.model.display_name) || 'Claude';
  const cw = data.context_window || {};
  const used = cw.total_input_tokens || 0;
  const CONTEXT_LIMIT = cw.context_window_size || 200000;

  const pct = cw.used_percentage != null
    ? Math.min(100, Math.round(cw.used_percentage))
    : Math.min(100, Math.round((used / CONTEXT_LIMIT) * 100));
  const filled = Math.round((pct / 100) * BAR_WIDTH);
  const empty = BAR_WIDTH - filled;

  // Colore della barra in base al riempimento.
  const barColor = pct >= 80 ? C.red : pct >= 50 ? C.yellow : C.green;
  const bar = barColor + '█'.repeat(filled) + C.gray + '░'.repeat(empty) + C.reset;

  const parts = [
    `${C.cyan}${C.bold}◆ ${model}${C.reset}`,
    `${bar} ${barColor}${pct}%${C.reset}`,
    `${C.gray}${fmt(used)}/${fmt(CONTEXT_LIMIT)}${C.reset}`,
  ];

  // Limiti di utilizzo abbonamento Claude.ai (se presenti: solo dopo la
  // prima risposta API di una sessione con piano a rate limit).
  const rl = data.rate_limits || {};
  const fiveHour = rateLimitPart('5h', rl.five_hour);
  const sevenDay = rateLimitPart('7d', rl.seven_day);
  if (fiveHour) parts.push(fiveHour);
  if (sevenDay) parts.push(sevenDay);

  process.stdout.write(parts.join('  '));
}

let input = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', (d) => (input += d));
process.stdin.on('end', () => main(input));
