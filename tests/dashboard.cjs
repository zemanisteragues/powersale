// Optional end-to-end check. Requires Playwright, Chrome, and a live local dashboard.
// Set RUN_BENCHMARK=1 to run the combined 30-task suite with retries.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const { pathToFileURL } = require('node:url');

async function check() {
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  const errors = [];
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1050 } });
    page.setDefaultTimeout(3500);
    page.on('pageerror', (e) => {
      console.error(e);
      errors.push(e.message);
    });
    const live = 'http://127.0.0.1:' + (process.env.DASHBOARD_PORT || 7878) + '/';
    const snap = (name) => page.screenshot({ path: 'target/' + name + '.png', fullPage: true });
    await page.goto(live);
    await snap('overview');
    // A stacked column must start at zero, with no gap between attempts.
    assert.ok(
      await page.locator('.column').evaluateAll((columns) =>
        columns.every((column) => {
          let edge = column.getBoundingClientRect().bottom;
          for (const bar of column.querySelectorAll('.bar')) {
            const box = bar.getBoundingClientRect();
            if (Math.abs(box.bottom - edge) > 1) return false;
            edge = box.top;
          }
          return true;
        }),
      ),
    );
    await page.getByRole('button', { name: 'Failed', exact: true }).click();
    assert.equal(await page.locator('#filter').inputValue(), 'failed');
    await page.locator('#filter').selectOption('');
    await page.evaluate(() => window.scrollTo(0, 0));
    const rows = page.locator('#taskTable tbody tr.row');
    const total = await rows.count();
    assert.ok([10, 20, 30].includes(total));
    assert.equal(await page.locator('.column').count(), total);
    if (total > 10) {
      for (const name of ['Algorithms', 'Practical']) {
        const group = page.locator(`[data-group="${name}"]`);
        await group.click();
        assert.equal(await rows.count(), 10);
        assert.equal(
          await group.locator('b').textContent(),
          (await rows.locator('.pill:not(.fail)').count()) + '/10',
        );
      }
      await page.locator('[data-group="All"]').click();
      assert.equal(await rows.count(), total);
    }
    const labels = { 10: 'Core', 20: 'Extra', 30: 'All' };
    assert.ok((await page.locator('#meta').textContent()).includes(labels[total] + ' · ' + total + ' tasks'));
    const failures = await rows.locator('.pill.fail').count();
    const names = await rows.locator('.rowname').allTextContents();
    // The longest name cannot be a proper substring of another task name.
    const example = names.map((name) => name.trim()).sort((a, b) => b.length - a.length)[0];
    const previous = await page.locator('#date').inputValue();
    await page.getByText('Run benchmark', { exact: true }).click();
    assert.equal(await page.locator('#suite').inputValue(), 'all');
    assert.deepEqual(
      await page.locator('#suite option').evaluateAll((options) => options.map((o) => o.value)),
      ['all', 'extra', 'core'],
    );
    if (process.env.RUN_BENCHMARK) {
      const started = page.waitForResponse(
        (r) => r.url() === live + 'api/run/all/2' && r.request().method() === 'POST',
      );
      await page.getByText('Start run').click();
      assert.equal((await started).status(), 202);
      await page.getByText(/Benchmark in progress/).waitFor();
      console.log('Started 30-task benchmark');
    } else {
      await page.locator('#suite').selectOption('extra');
      await page.locator('#cancel').click();
    }
    await page.locator('#filter').selectOption('failed');
    assert.equal(await rows.count(), failures);
    await page.locator('#filter').selectOption('passed');
    assert.equal(await rows.count(), total - failures);
    await page.locator('#filter').selectOption('');
    await page.locator('#search').fill(example);
    assert.equal(await rows.count(), 1);
    await rows.first().click();
    await page.locator('#panel details summary').first().click();
    await snap('drawer');
    await page.keyboard.press('Escape');
    await page.locator('#search').fill('');
    await page.locator('[data-sort=tokens]').click();
    await page.locator('.column').first().click();
    await page.locator('[data-attempt]').first().click();
    await page.locator('#close').click();
    const download = page.waitForEvent('download');
    await page.locator('#export').click();
    const file = await (await download).path();
    const exported = JSON.parse(fs.readFileSync(file));
    assert.equal(exported.tasks.length, total);
    assert.equal(exported.timestamp, Number(previous));
    assert.equal(exported.suite || 'core', labels[total].toLowerCase());
    await page.locator('nav a[href="#demo"]').click();
    await page.locator('.snippets').waitFor();
    await snap('training');
    await page.locator('nav a[href="#history"]').click();
    await page.locator('#kind').selectOption(labels[total].toLowerCase());
    const suiteRows = page.locator('[data-type="coding"]:visible');
    assert.ok((await suiteRows.count()) >= 1);
    assert.ok(
      (await suiteRows.allTextContents()).every((s) => s.includes(labels[total] + ' · ' + total + ' tasks')),
    );
    await page.locator('#kind').selectOption('coding');
    await page.locator('[data-type="coding"]').first().click();
    await page.locator('#filter').waitFor({ state: 'visible' });
    assert.equal(await page.locator('#date').inputValue(), previous);
    await page.locator('#theme').click();
    await snap('dark');
    await page.locator('#theme').click();
    for (const width of [1024, 820, 390, 360]) {
      await page.setViewportSize({ width, height: 860 });
      await page.locator('#filter').waitFor({ state: 'visible' });
      await page.evaluate(
        () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))),
      );
      await snap('overview-' + width);
      const filterBox = await page.locator('#filter').boundingBox();
      assert.ok(filterBox.x + filterBox.width <= width, 'filter fits at ' + width);
      assert.equal(
        await page.evaluate(() => document.documentElement.scrollWidth > innerWidth),
        false,
        'overflow ' + width,
      );
      if (width === 360) {
        await page.locator('#bar-next').click();
        await page.waitForFunction(() => document.querySelector('#bar-window').scrollLeft > 0);
        await page.locator('#bar-prev').click();
      }
    }
    if (process.env.RUN_BENCHMARK) {
      await page.waitForFunction(
        (prev) => !document.querySelector('#run').disabled && document.querySelector('#date').value !== prev,
        previous,
        {
          timeout: 720000,
        },
      );
      assert.equal(await rows.count(), 30);
      assert.match(await page.locator('#meta').textContent(), /All · 30 tasks/);
      assert.equal(await page.locator('.column').count(), 30);
      console.log('New run displayed automatically');
    }
    await page.setViewportSize({ width: 1280, height: 860 });
    // Failed attempts can be imported into an editable draft without sending it.
    // A perfect latest run still has a previous failed attempt in the bundled history.
    const picker = page.locator('#date');
    const options = await picker.locator('option').evaluateAll((options) => options.map((o) => o.value));
    let failedRun;
    for (const value of options) {
      await picker.selectOption(value);
      await page.locator('#filter').selectOption('failed');
      if (await rows.count()) {
        failedRun = value;
        break;
      }
    }
    assert.ok(failedRun, 'Bundled history contains a failed task to debug');
    await rows.first().click();
    const diagnostic = await page.locator('#panel .diagnostic').textContent();
    const signature = await page.locator('#panel .signature').textContent();
    if (await page.locator('#show-prompt').count()) {
      await page.locator('#show-prompt').click();
      assert.ok((await page.locator('#attempt-prompt').textContent()).includes(signature));
    }
    await page.locator('#debug-assistant').click();
    await page.locator('#chat-input').waitFor();
    const draft = await page.locator('#chat-input').inputValue();
    assert.ok(draft.includes(signature) && draft.includes(diagnostic));
    assert.equal(await page.locator('.chat-turn').count(), 0);
    await page.locator('#chat-input').fill('');
    await snap('assistant');
    await page.locator('#chat-file').setInputFiles({
      name: 'example.rs',
      mimeType: 'text/plain',
      buffer: Buffer.from('fn double(n: i32) -> i32 { n * 2 }'),
    });
    await page.locator('#chat-filename').getByText('example.rs').waitFor();
    await page.locator('nav a[href="#coding"]').click();
    await page.locator('#filter').waitFor({ state: 'visible' });
    assert.equal(await picker.inputValue(), failedRun);
    await page.locator('#filter').selectOption('failed');
    await rows.first().click();
    await page.locator('#debug-assistant').click();
    await page.locator('#chat-input').waitFor();
    assert.equal(await page.locator('#chat-input').inputValue(), '');
    await page.locator('#chat-filename').getByText('example.rs').waitFor();
    if (process.env.RUN_BENCHMARK) {
      const ask = async (question) => {
        await page.locator('#chat-input').fill(question);
        await page.locator('#chat-send').click();
        await page.waitForFunction(
          () =>
            !document.querySelector('#chat-error').hidden ||
            document.querySelector('.chat-turn:last-child [aria-busy=false]'),
          undefined,
          { timeout: 120000 },
        );
        assert.equal(await page.locator('#chat-error').textContent(), '');
        const reply = await page.locator('.chat-reply').last().textContent();
        console.log('Assistant:', reply);
        assert.ok(reply.trim().length > 0);
      };
      await ask('What is double(21)? Answer with only the number.');
      await ask('What does the same function return for 9? Answer with just the number.');
      assert.equal(await page.locator('.chat-turn').count(), 2);
      await snap('conversation');
      await page.locator('#chat-new').click();
      assert.equal(await page.locator('.chat-turn').count(), 0);
      if ((await page.locator('#chat-context').textContent()).includes('on')) {
        await ask('Which modules are declared in src/lib.rs? List only their names.');
        assert.match(await page.locator('.chat-sources').textContent(), /src\/lib\.rs/);
      }
    }
    await page.setViewportSize({ width: 390, height: 844 });
    await snap('assistant-mobile');
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
    await page.goto(pathToFileURL(path.resolve('runs/dashboard.html')).href);
    await page.locator('#run').click();
    await page.locator('.command').waitFor();
    assert.deepEqual(errors, []);
    console.log('Dashboard interaction checks passed');
  } finally {
    await browser.close();
  }
}
check().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
