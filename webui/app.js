async function search() {
  const base = document.getElementById('base').value.trim();
  const q = encodeURIComponent(document.getElementById('q').value.trim());
  const alpha = document.getElementById('alpha').value;
  const mode = document.getElementById('mode').value;
  const url = `${base}/search?q=${q}&alpha=${alpha}&mode=${mode}&top_k=50&rerank_k=20`;
  const res = await fetch(url);
  const data = await res.json();
  const root = document.getElementById('results');
  root.innerHTML = '';
  (data.results || []).forEach(r => {
    const div = document.createElement('div');
    div.className = 'result';
    div.innerHTML = `<div class="score">score: ${r.score.toFixed(4)} — ${r.doc_id}</div>
                     <h3>${r.title || '(no title)'}</h3>
                     <p>${r.text || ''}</p>`;
    root.appendChild(div);
    // After you render each search result
    div.innerHTML = `
    <h3 class="result-title" onclick="sendFeedback('${query}', '${doc.docid}', ${alpha})">${doc.title}</h3>
    <p>${doc.text.slice(0, 300)}...</p>
    `;

  });
}

document.getElementById('go').addEventListener('click', search);
document.getElementById('q').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') search();
});
async function sendFeedback(query, docid, alpha) {
  try {
    const body = {
      q: query,
      clicked_doc_id: docid,
      shown_alpha: alpha,
      reward: 1.0
    };
    const res = await fetch(`${API_BASE}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    });
    console.log("Feedback sent:", await res.json());
  } catch (err) {
    console.error("Feedback error:", err);
  }
}
