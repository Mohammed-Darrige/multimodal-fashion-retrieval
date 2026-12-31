const $ = (id) => document.getElementById(id);
const copy = {
  en: {
    help: "How it works",
    lang: "TR",
    heading: "Find your <em>style.</em>",
    placeholder: "Try “blue sneakers”",
    photo: "Use a photo",
    search: "Search",
    examples: "Try a search",
    reset: "Start over",
    results: "Closest matches",
    image: "Photo matches",
    close: "Close",
    similar: "Find similar",
    hint: "Describe an item in English or drop a photo here.",
    refine: "Add a detail, e.g. “striped”",
    photoHint: "Refine this photo in English, or choose a colour.",
    remove: "Remove photo",
    colour: "Any colour",
    reveal: "Show nearest items anyway",
    outside: "No close match in this collection.",
    noColour: "No other match in this colour. Try another colour.",
    loading: "Searching… The first search may take a moment.",
    about:
      "Search in English by item, colour or style. Or choose a JPG, PNG or WebP photo up to 5 MB. Photos are sent to this search server. With a photo attached, type a detail like “striped” and search again. The colour filter keeps the closest product type. Open any result to find similar pieces. Results are ranked by similarity, not availability.",
    drop: "Drop a photo to search",
    invalid: "Choose a JPG, PNG or WebP image up to 5 MB.",
    weak: "No close match. These are the nearest items in the collection.",
    empty: "No results. Try a different item.",
    busy: "Too many searches. Please try again in a minute.",
    error: "Search is unavailable. Please try again.",
    demo: "This demo searches 25 illustrations.",
  },
  tr: {
    help: "Nasıl çalışır?",
    lang: "EN",
    heading: "Tarzını <em>bul.</em>",
    placeholder: "Örn. “blue sneakers”",
    photo: "Fotoğraf seç",
    search: "Ara",
    examples: "Bir arama dene",
    reset: "Başa dön",
    results: "En yakın sonuçlar",
    image: "Fotoğrafa benzer ürünler",
    close: "Kapat",
    similar: "Benzerlerini bul",
    hint: "Ürünü İngilizce tarif et veya buraya fotoğraf bırak.",
    refine: "Detay ekle: “striped”",
    photoHint: "İngilizce bir detay ekle veya renk seç.",
    remove: "Fotoğrafı kaldır",
    colour: "Tüm renkler",
    reveal: "Yine de en yakın ürünleri göster",
    outside: "Katalogda yakın bir eşleşme yok.",
    noColour: "Bu renkte başka eşleşme yok. Farklı bir renk dene.",
    loading: "Aranıyor… İlk arama biraz sürebilir.",
    about:
      "Ürünü, rengini veya tarzını İngilizce yaz. İstersen 5 MB’a kadar JPG, PNG veya WebP fotoğraf seç. Fotoğraf arama sunucusuna gönderilir. Fotoğraf seçiliyken “striped” gibi bir detay yazıp yeniden ara. Renk filtresi en yakın ürün türünü korur. Bir sonucu açarak benzerlerini bulabilirsin. Sıralama stok durumuna değil, benzerliğe göre yapılır.",
    drop: "Aramak için fotoğrafı bırak",
    invalid: "En fazla 5 MB boyutunda JPG, PNG veya WebP seç.",
    weak: "Yakın bir eşleşme yok. Katalogdaki en benzer ürünleri gösteriyoruz.",
    empty: "Sonuç yok. Başka bir ürün dene.",
    busy: "Çok fazla arama yapıldı. Bir dakika sonra tekrar dene.",
    error: "Arama şu anda kullanılamıyor. Lütfen tekrar dene.",
    demo: "Bu demoda 25 çizim arasında arama yapabilirsin.",
  },
};
const examples = [
  ["red-tee", "Red striped tee", "Kırmızı çizgili tişört", "#f4d6c1"],
  ["green-bag", "Green backpack", "Yeşil sırt çantası", "#dbe2ae"],
  ["blue-shoe", "Blue sneakers", "Mavi spor ayakkabı", "#c5d9ed"],
  ["orange-glasses", "Orange sunglasses", "Turuncu güneş gözlüğü", "#f6dd91"],
  ["pink-purse", "Pink handbag", "Pembe el çantası", "#e4d3ed"],
];
let lang = localStorage.getItem("language") === "tr" ? "tr" : "en";
let request,
  preview,
  attachment,
  sourceId,
  lastText = "",
  available = [],
  selected = "",
  gated = false,
  items = null,
  message = "hint",
  demo = false;
const t = (key) => copy[lang][key];
function notice(key) {
  message = key;
  $("notice").textContent = key ? t(key) : "";
  $("notice").classList.toggle(
    "error",
    ["invalid", "error", "busy"].includes(key),
  );
}
function tile(label, url, colour, action) {
  const button = document.createElement("button");
  button.innerHTML =
    '<span class="frame"><img alt=""></span><span class="caption"><span></span><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 19 19 5M5 5h14v14"/></svg></span>';
  button.querySelector("img").src = url;
  button.querySelector(".caption span").textContent = label;
  if (colour) {
    button.className = "example";
    button.firstChild.style.backgroundColor = colour;
  }
  button.onclick = action;
  $("grid").append(button);
}
function paint() {
  document.documentElement.lang = lang;
  for (const key of ["help", "lang", "reset", "similar", "drop"])
    $(key).textContent = t(key);
  $("headline").innerHTML = t("heading");
  $("query").placeholder = t(preview ? "refine" : "placeholder");
  $("removePhoto").title = t("remove");
  $("removePhoto").setAttribute("aria-label", t("remove"));
  $("reveal").hidden = !gated;
  $("reveal").textContent = t("reveal");
  $("colour").hidden = gated || !available.length;
  $("colour").setAttribute("aria-label", t("colour"));
  $("colour").replaceChildren(
    new Option(t("colour"), ""),
    ...available.map((name) => new Option(name, name)),
  );
  $("colour").value = selected;
  $("query").setAttribute("aria-label", t("hint"));
  $("close").setAttribute("aria-label", t("close"));
  for (const [id, key] of [
    ["photo", "photo"],
    ["submit", "search"],
  ]) {
    $(id).querySelector("span").textContent = t(key);
    $(id).setAttribute("aria-label", t(key));
    $(id).title = t(key);
  }
  document.body.classList.toggle("compact", items !== null);
  $("reset").hidden = items === null;
  $("heading").textContent = t(
    items === null ? "examples" : preview ? "image" : "results",
  );
  $("heading").hidden = gated || message === "loading";
  notice(message);
  $("grid").replaceChildren();
  if (gated) return;
  if (items === null) {
    for (const [name, en, tr, bg] of examples) {
      tile(lang === "tr" ? tr : en, `/illustrations/${name}.png`, bg, () =>
        search(en),
      );
    }
  } else {
    for (const item of items)
      tile(item.title, item.image_url, null, () => showDialog(item));
  }
}
function showDialog(item) {
  $("title").textContent = item ? item.title : t("help");
  $("detail").hidden = $("similar").hidden = !item;
  $("description").hidden = !!item;
  if (item) {
    $("detail").src = item.image_url;
    $("similar").onclick = () => {
      $("modal").close();
      search("", null, item);
    };
  } else
    $("description").textContent = `${t("about")} ${demo ? t("demo") : ""}`;
  $("modal").showModal();
}
function setPhoto(file) {
  if (preview) URL.revokeObjectURL(preview);
  preview = file ? URL.createObjectURL(file) : null;
  attachment = file;
  $("removePhoto").hidden = !preview;
  if (preview) $("preview").src = preview;
  else $("preview").removeAttribute("src");
}
async function search(text, file, source, colour = "", excluded = null) {
  if (
    file &&
    (!["image/jpeg", "image/png", "image/webp"].includes(file.type) ||
      file.size > 5242880)
  )
    return notice("invalid");
  request?.abort();
  request = new AbortController();
  const { signal } = request;
  items = [];
  message = "loading";
  gated = false;
  selected = colour;
  available = [];
  sourceId = source?.id ?? excluded;
  lastText = text;
  setPhoto(file);
  paint();
  $("query").value = text;
  window.scrollTo(0, 0);
  try {
    if (source) {
      const image = await fetch(source.image_url, { signal });
      if (!image.ok) throw Error();
      file = await image.blob();
      if (signal.aborted) return;
      setPhoto(file);
    }
    const options = { method: "POST", signal };
    if (file) {
      options.body = new FormData();
      options.body.append("file", file, "query");
      options.body.append("top_k", sourceId ? "11" : "10");
      if (text) options.body.append("query", text);
      if (colour) options.body.append("colour", colour);
    } else {
      options.headers = { "Content-Type": "application/json" };
      options.body = JSON.stringify({ query: text, top_k: 10, colour });
    }
    const res = await fetch(
      "/api/search/" + (file ? "image" : "text"),
      options,
    );
    if (!res.ok)
      return notice(
        res.status === 429
          ? "busy"
          : file && [400, 413, 415, 422].includes(res.status)
            ? "invalid"
            : "error",
      );
    const data = await res.json();
    if (signal.aborted) return;
    available = data.available_colours ?? [];
    selected = data.colour || "";
    if (text && !data.query && selected && file) {
      lastText = "";
      if ($("query").value === text) $("query").value = "";
    }
    items = data.results.filter((item) => item.id !== sourceId).slice(0, 10);
    gated = items.length > 0 && data.ood_status === "hard_warning";
    message = !items.length
      ? selected
        ? "noColour"
        : "empty"
      : gated
        ? "outside"
        : data.ood_status === "soft_warning"
          ? "weak"
          : file
            ? "photoHint"
            : "";
    paint();
  } catch (err) {
    if (!signal.aborted) notice("error");
  }
}
$("lang").onclick = () => {
  lang = lang === "en" ? "tr" : "en";
  localStorage.setItem("language", lang);
  paint();
};
$("home").onclick = $("reset").onclick = () => {
  request?.abort();
  items = null;
  available = [];
  gated = false;
  lastText = selected = "";
  sourceId = null;
  setPhoto(null);
  $("query").value = "";
  message = "hint";
  paint();
  $("query").focus();
};
$("form").onsubmit = (e) => {
  e.preventDefault();
  const text = $("query").value.trim();
  if (attachment || text)
    search(text, attachment, null, text === lastText ? selected : "", sourceId);
  else $("query").focus();
};
$("reveal").onclick = () => {
  gated = false;
  message = "weak";
  paint();
};
$("colour").onchange = () =>
  search(lastText, attachment, null, $("colour").value, sourceId);
$("removePhoto").onclick = () => {
  const text = $("query").value;
  $("reset").click();
  $("query").value = text;
};
function upload(file) {
  const text = $("query").value.trim();
  search(text === lastText ? "" : text, file);
}
$("help").onclick = () => showDialog();
$("close").onclick = () => $("modal").close();
$("photo").onclick = () => $("file").click();
$("file").onchange = (e) => {
  if (e.target.files.length) upload(e.target.files[0]);
  e.target.value = "";
};
window.ondragover = (e) => {
  e.preventDefault();
  $("drop").hidden = false;
};
window.ondragleave = (e) => {
  if (!e.relatedTarget) $("drop").hidden = true;
};
window.ondrop = (e) => {
  e.preventDefault();
  $("drop").hidden = true;
  if (e.dataTransfer.files.length) upload(e.dataTransfer.files[0]);
};
paint();
fetch("/api/health")
  .then((r) => r.json())
  .then((d) => {
    demo = d.gallery_size === 25;
  })
  .catch(() => {});
