# Paket P11 — Adaptive Weighted Reciprocal Rank Fusion (ModernBERT & BM25)

Proyek Akhir Mata Kuliah **Deep Learning** — **Kelompok 7**  
**Judul Paper:** *Adaptive Weighted Reciprocal Rank Fusion Berbasis Kesepakatan Peringkat dan Inverse Document Frequency untuk Pencarian Dokumen Ilmiah dengan ModernBERT dan BM25*

## Anggota Tim
* **Ahmad Ibrahim** (NIM: 245150200010)
* **Putri Griselda Sonandi** (NIM: 245150200133)

---

## Ringkasan Proyek
Proyek ini mengkaji penggabungan hasil pencarian semantik padat (*dense retrieval*) menggunakan **`answerdotai/ModernBERT-base`** dan pencarian leksikal berbasis kata kunci menggunakan **`BM25Okapi`** pada korpus ilmiah **SciFact** (5.183 dokumen).

Perbaikan yang diusulkan (**Adaptive Weighted RRF**) menyesuaikan bobot *Weighted Reciprocal Rank Fusion* ($k = 60$) secara dinamis per kueri berdasarkan dua sinyal:
1. **Kesepakatan Peringkat Top-5 ($O_5$):** Jumlah irisan ID dokumen yang sama pada 5 hasil teratas kedua pencari.
2. **Keberadaan Istilah Langka ($\text{MaxIDF}$):** Skor *Inverse Document Frequency* maksimum dari token penyusun kueri.

Jika $O_5(q) < \tau_{\text{overlap}}$ dan $\text{MaxIDF}(q) \ge \tau_{\text{IDF}}$, sistem memprioritaskan pencocokan kata kunci dengan bobot **$(w_{\text{BM25}} = 0{,}7,\; w_{\text{MBERT}} = 0{,}3)$**; selainnya digunakan bobot **$(w_{\text{BM25}} = 0{,}3,\; w_{\text{MBERT}} = 0{,}7)$**.

---

## Struktur Repositori
* `Kelompok_7_P11_ModernBERT.ipynb` — *Notebook* utama eksperimen (verifikasi awal, ekstraksi *embedding* ModernBERT, pengindeksan BM25, modul `HybridRetrieverRRF`, penyetelan ambang validasi, dan evaluasi).
* `scifact_modernbert_corpus.npy` — *Cache* vektor *embedding* L2-normalized berdimensi `(5183, 768)` hasil *mean pooling* `ModernBERT-base` pada korpus SciFact.

---

## Spesifikasi Lingkungan
Eksperimen dijalankan menggunakan lingkungan berikut:
* **Python:** `3.13.16`
* **PyTorch:** `2.15.0+cu132` (GPU NVIDIA Tesla T4 untuk *caching*, CPU untuk fusi RRF)
* **Transformers:** `5.25.1`
* **Pustaka Pendukung:** `datasets`, `rank_bm25`, `numpy`, `tqdm`

---

## Cara Menjalankan Kode
1. Buka berkas `Kelompok_7_P11_ModernBERT.ipynb` di **Google Colab** (atau lingkungan Jupyter lokal).
2. *(Opsional)* Unggah berkas `scifact_modernbert_corpus.npy` ke direktori kerja `/content/` di Colab agar proses *encoding* 5.183 dokumen korpus (±3,6 menit) dapat dilewati otomatis. Jika tidak diunggah, skrip akan menghitung dan menyimpannya secara otomatis (disarankan menggunakan **Runtime > T4 GPU**).
3. Instal dependensi yang diperlukan:
   ```bash
   pip install -q -U transformers torch datasets rank_bm25 numpy tqdm
