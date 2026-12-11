/**
 * Headless accuracy check for the local EmotionAI demo.
 * Usage: node scripts/accuracy_puppeteer.mjs
 */
import puppeteer from 'puppeteer';

const BASE = process.env.EMO_URL || 'http://127.0.0.1:8080';

const cases = [
  ['big_smile.jpg', 'Happy'],
  ['soft_smile.jpg', 'Happy'],
  ['laugh.jpg', 'Happy'],
  ['woman_look.jpg', 'Neutral'],
  ['man_smile.jpg', 'Neutral'],
  ['happy_2.jpg', 'Neutral'],
  ['angry_look.jpg', 'Neutral'],
  ['wide_eyes.jpg', 'Neutral'],
  ['shock.jpg', 'Surprise'],
];

async function main() {
  const browser = await puppeteer.launch({
    headless: true,
    args: ['--no-sandbox', '--disable-web-security', '--allow-file-access-from-files'],
  });
  const page = await browser.newPage();
  page.setDefaultTimeout(120000);

  await page.goto(`${BASE}/accuracy_test.html`, { waitUntil: 'domcontentloaded' });

  // Wait until test finishes
  await page.waitForFunction(
    () => document.body && (document.body.dataset.result === 'PASS' || document.body.dataset.result === 'FAIL' || document.body.dataset.result === 'FATAL'),
    { timeout: 180000 }
  );

  const result = await page.evaluate(() => ({
    result: document.body.dataset.result,
    pass: document.body.dataset.pass,
    total: document.body.dataset.total,
    title: document.title,
    log: document.getElementById('log')?.innerText || '',
  }));

  console.log(result.log);
  console.log('\nRESULT', result.result, `${result.pass}/${result.total}`);
  await browser.close();
  if (result.result !== 'PASS') process.exit(1);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
