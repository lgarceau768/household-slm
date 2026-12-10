// Writes tests/fixtures/hrc_grade_parity.json from the real HRC grade() so the Python port can be checked.
// Run: bun scripts/hrc_grade_fixtures.ts   (HRC_REPO defaults to ~/Code/personal/household-report-card)
// All data here is SYNTHETIC (seeded PRNG); no real household numbers.
const HRC = Bun.env.HRC_REPO ?? `${Bun.env.HOME}/Code/personal/household-report-card`;
const { grade } = await import(`${HRC}/apps/server/src/grading/grade`);

function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const CATS: Record<string, string[]> = {
  Groceries: ['Supermarket', 'Warehouse'], Dining: ['Restaurants', 'Coffee'], Transport: ['Gas', 'Rideshare'],
  Utilities: ['Electric', 'Internet'], Shopping: ['Online', 'Clothing'], Fun: ['Streaming', 'Events'], Health: ['Pharmacy', 'Doctor'],
};
const catNames = Object.keys(CATS);
const MERCHANTS = ['alpha mart', 'beta bistro', 'gamma gas', 'delta power', 'epsilon shop', 'zeta cinema', 'eta pharmacy', 'theta cafe'];

function build(seed: number, opts: { empty?: boolean; netRefunds?: boolean; day?: number; noBalances?: boolean } = {}) {
  const R = rng(seed);
  const pick = <T,>(xs: T[]) => xs[Math.floor(R() * xs.length)]!;
  const money = (lo: number, hi: number) => Math.round((lo + R() * (hi - lo)) * 100) / 100;
  const period = '2026-0' + (1 + Math.floor(R() * 9));
  const daysInPeriod = new Date(Date.UTC(2026, Number(period.slice(5)), 0)).getUTCDate();
  const day = opts.day ?? 1 + Math.floor(R() * daysInPeriod);
  const asOf = `${period}-${String(day).padStart(2, '0')}`;
  const ctx = {
    period, start: `${period}-01`, end: `${period}-${daysInPeriod}`, as_of: asOf, prorate: day / daysInPeriod, days_elapsed: day,
    days_in_period: daysInPeriod, net_refunds: opts.netRefunds ?? R() < 0.3, balances: [] as any[],
  };
  const budget: any[] = [];
  let pos = 0;
  const line = (o: any) => budget.push({
    position: pos++, target: 0, prorated: true, match: {}, donor: false, relief_recipient: false, expected_day: null,
    personal_funded_by: null, subtotal_of: null, note: null, active: true, ...o,
  });
  const nSpend = 3 + Math.floor(R() * 4);
  const spendItems: string[] = [];
  for (let i = 0; i < nSpend; i++) {
    const c = catNames[i % catNames.length]!;
    const item = `${c} line`;
    spendItems.push(item);
    const kindOfMatch = R();
    const match = kindOfMatch < 0.5 ? { categories: [c] } : kindOfMatch < 0.8 ? { categories: [c], subcategories: [CATS[c]![0]!] } : { categories: [c], merchantGroups: [pick(MERCHANTS)] };
    line({ item, kind: 'spend', target: money(80, 900), prorated: R() < 0.85, match, donor: R() < 0.4, relief_recipient: R() < 0.7 });
  }
  line({ item: 'Utilities bill', kind: 'bill', target: money(60, 300), match: { categories: ['Utilities'] }, prorated: R() < 0.5, expected_day: 1 + Math.floor(R() * 28), donor: R() < 0.2 });
  line({ item: 'Gift fund', kind: 'info', target: money(20, 100), match: { merchantGroups: ['theta cafe'] }, personal_funded_by: 'Pat' });
  line({ item: 'Pat personal', kind: 'personal', target: money(100, 300), personal_funded_by: 'Pat' });
  line({ item: 'Sam personal', kind: 'personal', target: money(100, 300), personal_funded_by: 'Sam' });
  if (R() < 0.7) line({ item: 'Buffer', kind: 'buffer', target: money(50, 250) });
  if (R() < 0.6) line({ item: 'Card payoff', kind: 'debt', target: money(100, 800) });
  if (R() < 0.5) line({ item: 'Food total', kind: 'subtotal', target: 0, subtotal_of: spendItems.slice(0, 2) });
  if (R() < 0.15) line({ item: 'Retired line', kind: 'spend', target: 100, match: { categories: ['Fun'] }, active: false });

  const accounts = [
    { id: 'chk1', kind: 'checking', name: 'Joint Checking' },
    { id: 'cc1', kind: 'credit', name: 'Card One' },
    { id: 'cc2', kind: 'credit', name: 'Card Two' },
  ];
  const ledger: any[] = [];
  const n = opts.empty ? 0 : 15 + Math.floor(R() * 60);
  for (let i = 0; i < n; i++) {
    const a = pick(accounts);
    const roll = R();
    const d = 1 + Math.floor(R() * day);
    const date = `${period}-${String(d).padStart(2, '0')}`;
    let kind = 'spend', amount = -money(3, 220), category: string | null = pick(catNames), subcategory: string | null = null;
    if (roll < 0.05) { kind = 'refund'; amount = money(5, 60); }
    else if (roll < 0.12 && a.kind === 'credit') { kind = 'payment'; amount = money(100, 700); category = null; }
    else if (roll < 0.17) { kind = 'income'; amount = money(500, 2500); category = null; }
    else if (roll < 0.22) { category = null; }
    if (category && R() < 0.6) subcategory = pick(CATS[category]!);
    ledger.push({
      id: `t${seed}-${i}`, date, account_id: a.id, account_kind: a.kind, account_name: a.name, owner: pick(['Pat', 'Sam', null]),
      description: 'synthetic', merchant_clean: 'x', merchant_group: pick(MERCHANTS), category, subcategory, kind, amount,
      status: 'posted', one_off: R() < 0.1, reimbursable: R() < 0.07, note: null,
    });
  }
  if (!opts.noBalances && R() < 0.5) {
    ctx.balances = accounts.filter((a) => a.kind === 'credit').map((a) => {
      const start = money(500, 4000);
      return { account_id: a.id, name: a.name, kind: 'credit', start, now: Math.round((start + money(-600, 400)) * 100) / 100, as_of: asOf };
    });
  }
  return { ledger, budget, ctx };
}

function toCamel(c: any) {
  return {
    period: c.period, start: c.start, end: c.end, asOf: c.as_of, prorate: c.prorate, daysElapsed: c.days_elapsed,
    daysInPeriod: c.days_in_period, netRefunds: c.net_refunds, baselineSpend30d: null, balances: c.balances, dataThrough: {},
  };
}

const LINE_KEYS = ['item', 'kind', 'target', 'graded_target', 'actual', 'txns', 'measured', 'ratio', 'grade', 'delta', 'one_off',
  'ratio_ex_one_off', 'grade_ex_one_off', 'relief', 'adjusted', 'grade_adjusted', 'projected', 'exhausted_on', 'subtotal'];
const HEAD_KEYS = ['household_spend', 'card_spend', 'projected_spend', 'employer_covered', 'txn_count', 'payments_to_cards', 'new_charges',
  'debt_net', 'debt_source', 'unassigned_total'];

function expected(input: ReturnType<typeof build>) {
  const rc: any = grade(input.ledger as any, input.budget as any, toCamel(input.ctx) as any);
  return {
    overall: rc.overall,
    lines: rc.lines.map((l: any) => Object.fromEntries(LINE_KEYS.map((k) => [k, l[k] ?? null]))),
    headline: Object.fromEntries(HEAD_KEYS.map((k) => [k, rc.headline[k]])),
    debt_by_account: rc.debt_by_account,
  };
}

const scenarios: any[] = [];
const add = (name: string, input: ReturnType<typeof build>) => scenarios.push({ name, input, expected: expected(input) });
for (let s = 1; s <= 30; s++) add(`random-${s}`, build(s));
add('empty-ledger', build(101, { empty: true }));
add('day-1', build(102, { day: 1 }));
add('end-of-month', build(103, { day: 28 }));
add('net-refunds-on', build(104, { netRefunds: true }));
add('net-refunds-off', build(105, { netRefunds: false }));
add('no-balances', build(106, { noBalances: true }));
for (let s = 200; s < 206; s++) add(`extra-${s}`, build(s));

const out = `${import.meta.dir}/../tests/fixtures/hrc_grade_parity.json`;
await Bun.write(out, JSON.stringify({ generated_by: 'scripts/hrc_grade_fixtures.ts', scenarios }));
console.log(`wrote ${scenarios.length} scenarios to ${out}`);
