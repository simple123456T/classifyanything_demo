'use strict';
const $ = id => document.getElementById(id);
const keyName = 'classifyanything.tree.key';
if (!localStorage.getItem(keyName)) {
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  localStorage.setItem(keyName, Array.from(bytes, b => b.toString(16).padStart(2, '0')).join(''));
}
const workspace = localStorage.getItem(keyName);
let version = 0, dirty = true, busy = false, compatible = true, token = null, preview = '';
const messages = {create: '创建', edit: '编辑', learning: '纠错学习'};
const states = {need_training: '积累训练样本', need_validation: '等待完整验证图', rejected: '未通过验证，保留旧版', published: '已启用'};

function notice(text, error = false) {
  $('notice').textContent = text;
  $('notice').className = error ? 'error' : '';
}
function controls() {
  for (const id of ['save','refresh','labels','descriptions','history']) $(id).disabled = busy;
  $('save').disabled = busy || (!dirty && compatible);
  $('pick').disabled = busy || dirty || !version || !compatible;
  $('restore').disabled = busy || !$('history').value;
  $('submit').disabled = busy || !token;
  $('version').textContent = (version ? `版本 ${version}` : '新分类') + (dirty ? ' · 未保存' : '');
}
async function run(fn) {
  if (busy) return;
  busy = true; controls();
  try { await fn(); } catch (error) { notice(error.message, true); }
  finally { busy = false; controls(); }
}
async function api(path = '', method = 'GET', body) {
  const headers = {'X-Workspace-Key': workspace};
  if (body && !(body instanceof FormData)) {
    headers['Content-Type'] = 'application/json'; body = JSON.stringify(body);
  }
  const response = await fetch('/v1/trees/default' + path, {method, headers, body, cache: 'no-store'});
  const data = await response.json();
  if (method === 'GET' && response.status === 404) return null;
  if (!response.ok) throw new Error(data.message || data.detail?.[0]?.msg || '请求失败，请稍后重试。');
  return data;
}
function clearResult() {
  token = null; $('output').hidden = true; $('rows').replaceChildren(); $('validation').checked = false;
  if (preview) URL.revokeObjectURL(preview);
  preview = ''; $('preview').hidden = true; $('empty').hidden = false; $('preview').removeAttribute('src');
}
function definition() {
  const labels = [], stack = [], descriptions = Object.create(null);
  for (const raw of $('labels').value.split('\n')) {
    const line = raw.replaceAll('\t','  ').trimEnd();
    if (!line) continue;
    const depth = (line.length - line.trimStart().length) / 2;
    if (!Number.isInteger(depth) || depth > stack.length) throw new Error('请逐层缩进，每层两个空格。');
    stack.length = depth; stack.push(line.trim()); labels.push(stack.join(' / '));
  }
  if (!labels.length) throw new Error('请至少输入一个分类名称。');
  for (const line of $('descriptions').value.split('\n')) {
    if (!line.trim()) continue;
    const n = line.indexOf('='), path = line.slice(0,n).trim(), text = line.slice(n+1).trim();
    if (n<1 || !labels.includes(path) || !text || text.length>120 || Object.hasOwn(descriptions,path)) {
      throw new Error('每条描述请使用「完整路径 = 1 至 120 字描述」，同一路径只能填写一次。');
    }
    descriptions[path] = text;
  }
  return {labels,descriptions,version};
}
function progress(info) {
  $('progress').textContent = `训练图 ${info.training_images} 张　验证图 ${info.validation_images} 张　已启用 ${info.learned.length} 个纠错分类器` + (info.pending ? '　·　等待后台处理' : '');
  const entries = Object.entries(info.report?.classes || {}).filter(([,v]) => v.positive || v.negative);
  $('report').textContent = entries.length ? entries.map(([p,v]) => `${p}　${v.positive} 正 / ${v.negative} 负　${states[v.status]}`).join('\n') : '每类至少需要 6 个正例、10 个负例，以及独立的验证图。只有通过验证的分类器才会启用。';
}
async function reload() {
  const info = await api();
  if (!info) { notice('首次使用可直接保存示例，也可以替换成自己的类别。'); return; }
  clearResult(); version = info.version; dirty = false; compatible = info.compatible;
  const parents = [];
  $('labels').value = info.labels.map(path => {
    const parts = path.split(' / '), level = parts.length-1;
    const nested = level > 0 && parents[level-1] === parts.slice(0,level).join(' / ');
    const depth = nested ? level : 0;
    parents.length = depth; parents.push(path);
    return nested ? '  '.repeat(depth) + parts.at(-1) : path;
  }).join('\n');
  $('descriptions').value = Object.entries(info.descriptions).map(([p,t]) => `${p} = ${t}`).join('\n');
  $('extra').open = !!$('descriptions').value;
  $('history').replaceChildren(new Option('选择旧版本',''));
  for (const h of info.history.slice(1)) {
    $('history').add(new Option(`版本 ${h.version} · ${messages[h.reason] || '恢复'} · ${h.created.slice(0,10)}`, h.version));
  }
  progress(info);
  notice(compatible ? `已加载 ${info.labels.length} 条分类路径，可以选择图片。` : '模型或参考库已变化，请重新保存分类。', !compatible);
}
function showOpinion(review, receipt) {
  if (receipt !== token) return;
  const labels = {yes:'建议匹配', no:'建议不匹配', uncertain:'仍需人工判断'};
  const text = {disabled:'',not_needed:'',busy:'复核繁忙，保留初判。',timeout:'复核超时，保留初判。',unavailable:'复核不可用，保留初判。',pending:'后台复核中…',complete:`复核建议：${review.root} · ${labels[review.suggestion]}（未改动初判）`};
  $('opinion').textContent = text[review.state];
  if (review.state === 'pending') setTimeout(async () => {
    if (token !== receipt) return;
    try { showOpinion(await api('/opinion','POST',{feedback_token:receipt}), receipt); }
    catch { showOpinion({state:'unavailable'}, receipt); }
  }, 2000);
}
function render(data) {
  token = data.feedback_token;
  showOpinion(data.review || {state:"disabled"}, token);
  $('matches').textContent = data.is_unknown ? '未分类 · 没有类别达到门槛' : `已匹配：${data.matches.join('、')}`;
  for (const item of data.details) {
    const row = $('rows').insertRow();
    row.insertCell().textContent = item.path;
    const cell = row.insertCell(); cell.className = item.decision === 'rejected' ? 'no' : 'yes';
    cell.textContent = {direct:'直接命中',inherited:'子类归入',rejected:'未命中'}[item.decision];
    row.insertCell().textContent = item.score.toFixed(4) + (item.source === 'feedback' ? ' · 学习' : '');
    const select = document.createElement('select'); select.dataset.path = item.path;
    select.setAttribute('aria-label',`${item.path} 的人工反馈`);
    for (const [label,value] of [['不反馈',''],['匹配','1'],['不匹配','0']]) select.add(new Option(label,value));
    row.insertCell().append(select);
  }
  $('output').hidden = false;
}
async function classify(file) {
  if (!file || busy) return;
  if ($('pick').disabled) { notice('请先保存分类。',true); return; }
  await run(async () => {
    clearResult(); notice('正在分类…');
    preview = URL.createObjectURL(file); $('preview').src = preview; $('preview').hidden = false; $('empty').hidden = true;
    const form = new FormData(); form.set('version',String(version)); form.set('file',file);
    render(await api('/classify','POST',form)); notice(`${file.name} · 版本 ${version} · 分类完成`);
  });
}
for (const id of ['labels','descriptions']) $(id).oninput = () => {dirty = true; clearResult(); controls(); notice('分类已修改，请保存后再识别。');};
$('save').onclick = () => run(async () => {const body = definition(); notice('正在编译名称并计算分类门槛…'); await api('','PUT',body); await reload();});
$('refresh').onclick = () => { if (!dirty || !version || confirm('刷新会丢弃未保存的修改，继续吗？')) run(reload); };
$('history').onchange = controls;
$('restore').onclick = () => run(async () => {
  const target = Number($('history').value);
  if (!confirm(`将版本 ${target} 恢复为新版本？未保存的修改将丢失。`)) return;
  await api('/restore','POST',{version,target}); await reload();
});
$('pick').onclick = () => $('file').click();
$('file').onchange = () => {const file = $('file').files[0]; $('file').value=''; classify(file);};
$('drop').ondragover = e => {e.preventDefault(); $('drop').classList.add('over');};
$('drop').ondragleave = () => $('drop').classList.remove('over');
$('drop').ondrop = e => {e.preventDefault(); $('drop').classList.remove('over'); classify(e.dataTransfer.files[0]);};
$('submit').onclick = () => run(async () => {
  const answers = Object.create(null);
  for (const el of $('rows').querySelectorAll('select')) if (el.value) answers[el.dataset.path] = el.value === '1';
  if (!Object.keys(answers).length) throw new Error('请先选择要反馈的分类。');
  await api('/feedback','POST',{feedback_token:token,answers,validation:$('validation').checked});
  const info = await api(); progress(info);
  notice('反馈已记录。后台验证通过后会发布新版本，点击“刷新版本”查看进度。');
});
run(reload);
