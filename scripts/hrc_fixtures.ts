/**
 * Writes the parity fixture for the Python oracle port. All inputs are synthetic.
 * Run from the HRC repo so bun resolves its dependencies:
 *   cd "$HRC_REPO" && bun <this repo>/scripts/hrc_fixtures.ts > <this repo>/tests/fixtures/hrc_parity.json
 */
const HRC = Bun.env.HRC_REPO ?? '/Users/lgarceau/Code/personal/household-report-card';
const src = HRC + '/apps/server/src';
const { cleanMerchant, detectKind } = await import(src + '/pipeline/normalize');
const { Categorizer } = await import(src + '/pipeline/categorize');
const { openDb, setDb } = await import(src + '/db');

// ---- clean_merchant inputs -------------------------------------------------
const cm: string[] = [
  // noise prefixes
  'SQ *BLUE BOTTLE COFFEE', 'SQ*CORNER BAKERY', 'TST* TACO PLACE', 'TST*PIZZA HUT 123', 'SP LEATHER GOODS CO',
  'PY *LOCAL FLORIST', 'PY*GARDEN SHOP', 'PAYPAL *SOMESELLER', 'PAYPAL*ETSYSELLER', 'TOAST*BURGER JOINT',
  'CLOVER *SANDWICH SHOP', 'CLOVER*DELI', 'DD *DOORDASH BURRITO', 'DD*DOORDASH PIZZA', 'WWW.EXAMPLESHOP.COM',
  'WWW EXAMPLESHOP COM', 'IN *YOGA STUDIO', 'IN*CLIMB GYM', 'EIG*WEBHOST', 'GOOGLE *STORAGE', 'GOOGLE*YOUTUBE',
  'APPLE.COM/BILL', 'MSFT *OFFICE365', 'MSFT*XBOX', 'sq *lowercase cafe', 'Tst* Mixed Case Diner',
  // debit wrappers
  'DEBIT CARD PURCHASE - HARBOR GROCER', 'DEBIT CARD PURCHASE HARBOR GROCER', 'POS PURCHASE - GAS N GO 4411',
  'POS DEBIT - PIZZA SHOP', 'CHECKCARD 0412 CORNER MARKET', 'CHECKCARD 1203 - BOOK STORE',
  'PURCHASE AUTHORIZED ON 04/12 SUNNY DINER', 'PURCHASE AUTHORIZED ON 12/31 - MOUNTAIN CAFE',
  'DEBIT PURCHASE - ELM STREET PHARMACY', 'debit card purchase - lowercase market', 'POS PURCHASE SQ *DONUT SHOP',
  'DEBIT CARD PURCHASE - TST* THAI KITCHEN CHARLOTTE NC',
  // Amazon variants
  'AMZN MKTP US*2K4AB1CD0', 'AMZN MKTP US', 'AMZN MKTP US*', 'AMAZON.COM*1A2B3C4D', 'AMAZON.COM', 'AMAZON.COM*',
  'AMAZON MKTPLACE*XY12', 'AMAZON MKTPL*XY12', 'AMAZON MKTP', 'AMZN DIGITAL*AB12', 'AMZN DIGITAL', 'AMAZON RETA*AB12',
  'AMAZON RETA* AB12', 'AMAZON RETA', 'AMAZON PRIME*XX99', 'Amazon.com*lowercase1', 'AMZN MKTP US*ZZ9 SEATTLE WA',
  'AMAZON.COM*AB12 AMZN.COM/BILL WA', 'AMZN  MKTP  US*QQ1',
  // store numbers
  'HARBOR GROCER #1234', 'HARBOR GROCER 1234', 'HARBOR GROCER #12', 'HARBOR GROCER #1', 'HARBOR GROCER 12',
  'HARBOR GROCER 1', 'HARBOR GROCER 123', 'GAS N GO #00987', 'GAS N GO 00987', 'STORE 99', 'STORE 100',
  '7-ELEVEN 12', '7-ELEVEN #12', 'ROUTE 66 DINER', 'ROUTE 66', 'BIG BOX 0456 CHARLOTTE NC', 'CORNER MARKET #12 NC',
  'WAREHOUSE CLUB #0042', 'FUEL STOP #5',
  // phone numbers
  'ACME SUPPLY 800-555-0100', 'ACME SUPPLY 800-555-', 'ACME SUPPLY 800-555-01', 'ACME SUPPLY 888-555-1234 CA',
  'CITY UTILITIES 704-555-0199', 'NETFLIX.COM 866-579-7172', 'LOCAL SHOP 555-1234',
  // state suffix
  'BOOK STORE CHARLOTTE NC', 'BOOK STORE NC', 'BOOK STORE  NC', 'DINER AUSTIN TX', 'SHOP CA', 'SHOP Ca', 'SHOP N',
  'SHOP NYC', 'CAFE 12 NC', 'THE GAP OUTLET WA',
  // zips
  'FURNITURE OUTLET 28202', 'FURNITURE OUTLET 28202-1234', 'FURNITURE OUTLET 2820', 'FURNITURE OUTLET 282021',
  'FURNITURE OUTLET NC 28202', 'FURNITURE OUTLET 28202 NC',
  // payments, interest, fees, cashback, transfers, income
  'CAPITAL ONE MOBILE PYMT', 'CAPITAL ONE ONLINE PYMT AUTHORIZED', 'ONLINE PAYMENT THANK YOU', 'PAYMENT THANK YOU',
  'AUTOPAY PAYMENT', 'CARDMEMBER SERV ACH PMT', 'INTEREST CHARGE ON PURCHASES', 'PURCHASE INTEREST CHARGE',
  'ANNUAL MEMBERSHIP FEE', 'LATE FEE', 'FOREIGN TRANSACTION FEE', 'CASH BACK REWARD', 'CASHBACK REWARD',
  'REWARDS REDEMPTION', 'STATEMENT CREDIT', 'CHASE CREDIT CRD AUTOPAY', 'PAYMENT TO CHASE CARD 1234',
  'AMEX EPAYMENT ACH PMT', 'DISCOVER E-PAYMENT', 'DISCOVER EPAYMENT', 'CITI CARD ONLINE', 'WITHDRAWAL TO SAVINGS',
  'DEPOSIT FROM CHECKING', 'TRANSFER TO SAVINGS', 'TRANSFER FROM SHARE',
  'ACME CORP PAYROLL DIRECT DEP', 'ACME CORP PAYROLL', 'VENMO CASHOUT', 'ZELLE FROM A FRIEND', 'INTEREST PAID 0.05',
  'MOBILE DEPOSIT', 'IRS TREAS 310 TAX REF',
  // punctuation / symbols / whitespace / edge cases
  'THE (BEST) SHOP!!!', 'JOE\'S PIZZA & SUBS', 'A&W RESTAURANT', 'SHOP---NAME', '***STARS***', '...DOTS...', '  PADDED SHOP  ',
  'TAB\tSEPARATED\tSHOP', 'MULTI   SPACE    SHOP', 'UNDER_SCORE_SHOP', 'PCT 50% OFF SHOP', 'AT@SIGN SHOP', 'PLUS+SHOP',
  'COMMA, SHOP', 'SLASH/SHOP/NAME', 'DASH-SHOP-NAME', 'QUOTE "SHOP"', "APOSTROPHE'S", '', ' ', '#', '123', 'NC', '12345',
  '#123', 'A', '-', '*', 'SQ *', 'SP ', 'WWW.', 'AMAZON.COM*', 'CAFEÉ CRÈME', 'NAÏVE CAFE 12',
  // combined
  'SQ *COFFEE HOUSE #12 CHARLOTTE NC 28202', 'TST* BURGER BAR 800-555-0111 NC', 'DEBIT CARD PURCHASE - SP GADGETS 55 TX',
  'DD *DOORDASH*TACO 855-973-1040 CA', 'PAYPAL *STEAMGAMES 425-952-2985 WA', 'IN *CLIMB GYM #3 NC',
  'WWW.BIGSHOP.COM 12', 'GOOGLE *GSUITE EXAMPLE.COM CA', 'APPLE.COM/BILL 866-712-7753 CA', 'MSFT *E0300SZXRM 800-642-7676 WA',
  'AMZN MKTP US*1X2Y3Z4 AMZN.COM/BILL WA', 'AMAZON RETA*MN5OP 1', 'CHECKCARD 0501 SQ *LATTE LAB 12 NC',
];

// ---- detect_kind inputs ----------------------------------------------------
const kinds = ['credit', 'checking', 'savings', 'investment'] as const;
const descs = [
  'INTEREST CHARGE ON PURCHASES', 'PURCHASE INTEREST CHARGED', 'ANNUAL MEMBERSHIP FEE', 'LATE FEE - MARCH',
  'Late Fee', 'FOREIGN TRANSACTION FEE', 'CASH ADVANCE FEE', 'RETURNED PAYMENT FEE', 'OVERLIMIT FEE',
  'CAPITAL ONE MOBILE PYMT', 'AUTOPAY PAYMENT THANK YOU', 'BALANCE TRANSFER', 'CREDIT CARD PAYMENT', 'MOBILE PAYMENT',
  'AUTOMATIC PAYMENT', 'CARDMEMBER SERV', 'CASH BACK REWARD', 'REWARDS REDEMPTION', 'STATEMENT CREDIT',
  'CAPITAL ONE', 'CAPITAL ONE ONLINE PMT', 'CAPITAL ONE MOBILE PAYMENT', 'CAPITAL ONE BANK', 'CHASE CREDIT CRD',
  'PAYMENT TO CHASE CARD', 'CARDMEMBER', 'AMEX EPAYMENT', 'DISCOVER EPAYMENT', 'DISCOVER E-PAYMENT', 'CITI CARD',
  'WITHDRAWAL TO SAVINGS', 'WITHDRAWAL TO MY CHECKING', 'DEPOSIT FROM SAVINGS', 'DEPOSIT FROM JOINT CHECKING',
  'TRANSFER TO SAVINGS', 'TRANSFER FROM CHECKING', 'TRANSFER TO SHARE', 'TRANSFER TO BROKERAGE', 'HARBOR GROCER',
  'ACME PAYROLL', 'REFUND HARBOR GROCER', 'ELM PHARMACY',
];
const issuers: (string | null | undefined)[] = [null, undefined, '', 'Merchandise', 'Payment/Credit', 'Card|Payment', 'Payment', 'payment', 'Dining|Restaurants', 'Payment/Credit Card'];
const dk: any[] = [];
for (const d of descs)
  for (const k of kinds)
    for (const amount of [-42.5, 42.5, 0])
      dk.push({ description: d, amount, issuer_category: null, account_kind: k });
for (const d of ['HARBOR GROCER', 'PAYMENT THANK YOU', 'AUTOPAY', 'ELM PHARMACY'])
  for (const iss of issuers)
    for (const amount of [-10, 10]) dk.push({ description: d, amount, issuer_category: iss ?? null, account_kind: 'credit' });
const detectOut = dk.map((x) => detectKind({ description: x.description, amount: x.amount, issuerCategory: x.issuer_category, accountKind: x.account_kind }));

// ---- categorizer fixture ---------------------------------------------------
const rules = [
  { id: 1, priority: 10, pattern: 'VAPE|SMOKE SHOP', field: 'description', account_kind: null, direction: null, kind: null, merchant_group: 'Vape Shop', category: 'Personal Care', subcategory: 'Vape & tobacco', note: null, enabled: 1 },
  { id: 2, priority: 20, pattern: '^ACME PAYROLL', field: 'merchant', account_kind: 'depository', direction: 'in', kind: 'income', merchant_group: 'Acme Payroll', category: 'Income & Credits', subcategory: 'Paycheck', note: null, enabled: 1 },
  { id: 3, priority: 20, pattern: 'GYM', field: 'merchant', account_kind: 'credit', direction: 'out', kind: null, merchant_group: null, category: 'Health & Fitness', subcategory: 'Gym membership', note: null, enabled: 1 },
  { id: 4, priority: 30, pattern: 'VENMO', field: 'counterparty', account_kind: 'checking', direction: null, kind: 'transfer', merchant_group: null, category: null, subcategory: null, note: null, enabled: 1 },
  { id: 5, priority: 5, pattern: 'Dining', field: 'issuer_category', account_kind: null, direction: null, kind: null, merchant_group: null, category: 'Dining & Bars', subcategory: 'Restaurant', note: null, enabled: 1 },
  { id: 6, priority: 1, pattern: '(', field: 'description', account_kind: null, direction: null, kind: null, merchant_group: null, category: 'Shopping', subcategory: null, note: null, enabled: 1 },
  { id: 7, priority: 1, pattern: 'HARBOR', field: 'description', account_kind: null, direction: null, kind: null, merchant_group: null, category: 'Shopping', subcategory: null, note: null, enabled: 0 },
  { id: 8, priority: 40, pattern: 'SUBSCRIPTION BOX', field: 'description', account_kind: 'savings', direction: 'out', kind: 'spend', merchant_group: 'Box', category: 'Shopping', subcategory: 'General merchandise', note: null, enabled: 1 },
];
const mapRows = [
  { merchant_clean: 'HARBOR GROCER', merchant_group: 'Harbor Grocer', category: 'Groceries', subcategory: 'Supermarket' },
  { merchant_clean: 'HARBOR GROCER EXPRESS', merchant_group: null, category: 'Groceries', subcategory: 'Convenience' },
  { merchant_clean: 'CORNER MARKET', merchant_group: null, category: 'Groceries', subcategory: 'Supermarket' },
  { merchant_clean: 'BLUE BOTTLE COFFEE', merchant_group: 'Blue Bottle', category: 'Dining & Bars', subcategory: 'Coffee' },
  { merchant_clean: 'AMAZON MARKETPLACE', merchant_group: 'Amazon', category: 'Shopping', subcategory: 'Online retail' },
  { merchant_clean: 'CLOUD VAPE CO', merchant_group: 'Cloud Vape', category: 'Shopping', subcategory: 'Vape & tobacco' },
  { merchant_clean: 'SHORT', merchant_group: null, category: 'Shopping', subcategory: 'General merchandise' },
  { merchant_clean: 'ELM STREET PHARMACY CHAIN', merchant_group: null, category: 'Health & Fitness', subcategory: 'Pharmacy' },
  { merchant_clean: 'GAS N GO', merchant_group: 'Gas N Go', category: 'Transportation', subcategory: 'Gas & convenience' },
  { merchant_clean: 'ACME PAYROLL', merchant_group: null, category: 'Shopping', subcategory: null },
];
const overrides = [
  { txn_id: 'o1', category: 'Gifts', subcategory: 'Holiday gift', merchant_group: 'Override Group', kind: 'spend' },
  { txn_id: 'o2', category: null, subcategory: null, merchant_group: null, kind: 'transfer' },
  { txn_id: 'o3', category: null, subcategory: null, merchant_group: 'Only Group', kind: null },
];
const txns: any[] = [];
let n = 0;
const add = (description: string, amount: number, account_kind: string, extra: any = {}) =>
  txns.push({ id: extra.id ?? 't' + ++n, description, counterparty: null, issuer_category: null, amount, account_kind, ...extra });
const cases: [string, number, string, any?][] = [
  ['SQ *BLUE BOTTLE COFFEE 12 NC', -5.5, 'credit'], ['HARBOR GROCER #1234', -80, 'credit'], ['HARBOR GROCER 0123 CHARLOTTE NC', -80, 'credit'],
  ['HARBOR GROCER EXPRESS 22', -12, 'credit'], ['HARBOR GROCER EXPRESS', -12, 'checking'], ['HARBOR GRO', -12, 'credit'],
  ['HARBOR GROCER', 15, 'credit'], ['CORNER MARKET #12 NC', -20, 'checking'], ['CORNER MARKET', -20, 'credit'],
  ['AMZN MKTP US*2K4AB1CD0', -33, 'credit'], ['AMZN MKTP US*2K4AB1CD0', 33, 'credit'], ['AMAZON.COM*1A2B3C4D', -9, 'credit'],
  ['CLOUD VAPE CO 55', -30, 'credit'], ['CLOUD VAPE CO', -30, 'checking'], ['SMOKE SHOP DOWNTOWN', -18, 'credit'], ['VAPE LAB', -18, 'checking'],
  ['SHORT', -3, 'credit'], ['SHORT ORDER', -3, 'credit'], ['SHORT 123', -3, 'credit'], ['ELM STREET PHARMACY', -14, 'credit'],
  ['ELM STREET PHARMACY CHAIN DOWNTOWN', -14, 'credit'], ['GAS N GO #00987', -41, 'credit'], ['GAS N GO', -41, 'savings'],
  ['ACME PAYROLL DIRECT DEP', 2500, 'checking'], ['ACME PAYROLL DIRECT DEP', 2500, 'savings'], ['ACME PAYROLL DIRECT DEP', 2500, 'credit'],
  ['ACME PAYROLL DIRECT DEP', -2500, 'checking'], ['EMPLOYER XYZ PAYROLL', 1800, 'checking'], ['ZELLE FROM A FRIEND', 50, 'checking'],
  ['LOCAL GYM MEMBERSHIP', -45, 'credit'], ['LOCAL GYM MEMBERSHIP', 45, 'credit'], ['LOCAL GYM MEMBERSHIP', -45, 'checking'],
  ['CAPITAL ONE MOBILE PYMT', 500, 'credit'], ['CAPITAL ONE MOBILE PYMT', -500, 'checking'], ['CAPITAL ONE', -500, 'checking'],
  ['AUTOPAY PAYMENT THANK YOU', 300, 'credit'], ['INTEREST CHARGE ON PURCHASES', -22, 'credit'], ['LATE FEE', -29, 'credit'],
  ['ANNUAL MEMBERSHIP FEE', -95, 'credit'], ['CASH BACK REWARD', 12, 'credit'], ['STATEMENT CREDIT', 10, 'credit'],
  ['TRANSFER TO SAVINGS', -200, 'checking'], ['DEPOSIT FROM CHECKING', 200, 'savings'], ['WITHDRAWAL TO SAVINGS', -200, 'investment'],
  ['VENMO CASHOUT', 40, 'checking', { counterparty: 'VENMO' }], ['VENMO PAYMENT', -40, 'checking', { counterparty: 'VENMO' }],
  ['VENMO PAYMENT', -40, 'credit', { counterparty: 'VENMO' }], ['POS PURCHASE', -40, 'checking', { counterparty: 'SQ *DONUT SHOP 12 NC' }],
  ['POS PURCHASE', -40, 'credit', { counterparty: 'SQ *DONUT SHOP 12 NC' }], ['POS PURCHASE', -40, 'checking', { counterparty: '' }],
  ['UNKNOWN MERCHANT 1', -10, 'credit'], ['UNKNOWN MERCHANT 1', 10, 'credit'], ['UNKNOWN MERCHANT 2', -10, 'checking'],
  ['UNKNOWN MERCHANT 2', 10, 'checking'], ['SOME DINER', -25, 'credit', { issuer_category: 'Dining' }],
  ['SOME DINER', -25, 'credit', { issuer_category: 'Restaurants' }], ['SOME DINER', -25, 'credit', { issuer_category: 'Merchandise' }],
  ['STATION', -25, 'credit', { issuer_category: 'Gas Stations' }], ['STATION', -25, 'credit', { issuer_category: 'Merchandise|Gas Stations' }],
  ['STATION', -25, 'credit', { issuer_category: ' Fuel | other ' }], ['STATION', -25, 'checking', { issuer_category: 'FOOD & DRINK' }],
  ['STATION', -25, 'credit', { issuer_category: 'Unmapped' }], ['STATION', -25, 'credit', { issuer_category: '' }],
  ['HOTEL STAY', -300, 'credit', { issuer_category: 'Accommodation' }], ['SOME SUBSCRIPTION BOX', -15, 'savings'],
  ['SOME SUBSCRIPTION BOX', -15, 'checking'], ['SOME SUBSCRIPTION BOX', 15, 'savings'],
  ['OVERRIDE ME', -10, 'credit', { id: 'o1' }], ['TRANSFER ME', -10, 'checking', { id: 'o2' }],
  ['GROUP ME', -10, 'checking', { id: 'o3' }], ['HARBOR GROCER', -10, 'credit', { id: 'o3' }],
  ['REFUND SHOP', 20, 'credit'], ['PAYMENT THANK YOU', 20, 'credit', { issuer_category: 'Payment/Credit' }],
  ['MISC', 5, 'credit', { issuer_category: 'Card|Payment' }], ['MISC', 5, 'credit', { issuer_category: 'Payment' }],
  ['', -1, 'credit'], ['#123', -1, 'checking'], ['HARBOR  GROCER', -1, 'credit'], ['harbor grocer 12', -1, 'credit'],
];
for (const c of cases) add(c[0], c[1], c[2], c[3] ?? {});

const d = openDb(':memory:');
setDb(d);
const insR = d.query('INSERT INTO rules (id, priority, pattern, field, account_kind, direction, kind, merchant_group, category, subcategory, note, enabled) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)');
for (const r of rules) insR.run(r.id, r.priority, r.pattern, r.field, r.account_kind, r.direction, r.kind, r.merchant_group, r.category, r.subcategory, r.note, r.enabled);
const insM = d.query('INSERT INTO category_map (merchant_clean, merchant_group, category, subcategory) VALUES (?,?,?,?)');
for (const m of mapRows) insM.run(m.merchant_clean, m.merchant_group, m.category, m.subcategory);
const insO = d.query('INSERT INTO txn_overrides (txn_id, category, subcategory, merchant_group, kind) VALUES (?,?,?,?,?)');
for (const o of overrides) insO.run(o.txn_id, o.category, o.subcategory, o.merchant_group, o.kind);
const cat = new Categorizer();
const catOut = txns.map((t) => cat.categorize(t));
const firstRule = txns.map((t) => cat.firstRuleId(t));

console.log(JSON.stringify({
  clean_merchant: { inputs: cm, outputs: cm.map(cleanMerchant) },
  detect_kind: { inputs: dk, outputs: detectOut },
  categorizer: { rules, map_rows: mapRows, overrides, txns, outputs: catOut, first_rule_ids: firstRule },
}, null, 1));
