# MLOps Pipeline: DVC + AutoGluon + MLflow + Jenkins

Uctan uca, reproduklenebilir bir makine ogrenmesi pipeline'i: veri versiyonlama, otomatik model egitimi, deney takibi, CI/CD ile otomatik calistirma ve **yeni veri geldiginde modeli guncelleme (drift/runtime update) senaryosu**.

Bu proje, uc ayri deneme reposunda (DVC pipeline, MLflow tracking, AutoGluon retrain demo) dagitik duran fikirleri tek, tutarli bir MLOps anlatisinda birlestirir.

---

## Mimari

```
data/raw/data.csv ──▶ preprocess ──▶ data/processed/train.csv
                                            │
                                            ▼
                                     train (AutoGluon)
                                     ├─▶ models/predictor/
                                     ├─▶ data/processed/test.csv
                                     ├─▶ reports/metrics.json
                                     └─▶ MLflow run "train"
                                            │
                    ┌───────────────────────┼───────────────────────┐
                    ▼                                                ▼
              evaluate                                    update (yeni veri gelince)
              └─▶ reports/eval.json         data/raw/new_data.csv + models/predictor
                                             └─▶ models/predictor_v2/
                                             └─▶ reports/update_comparison.json
                                             └─▶ MLflow run "runtime_update"
                    │                                                │
                    └───────────────────────┬───────────────────────┘
                                             ▼
                                       report (HTML)
                                             │
                                             ▼
                                 Jenkins CI: test → dvc repro → publish
```

## Kullanilan Bilesenler

| Bilesen | Rol |
|---|---|
| **DVC** | `dvc.yaml` ile 5 asamali, bagimlilik takipli, reproduklenebilir pipeline (`dvc repro` tek komutla bastan sona calisir) |
| **AutoGluon** | `TabularPredictor` ile otomatik model secimi/egitimi (metin + sayisal karisik ozellik destegi) |
| **MLflow** | Her egitim ve guncelleme kosusu icin parametre/metrik/model artifact loglama (`mlruns/`) |
| **Jenkins** | Test → veri cekme → pipeline'i yeniden calistirma → metrik diff → HTML rapor yayinlama |
| **pytest** | Konfigurasyon ve veri semasi uzerinde hizli smoke testleri (CI'da egitimden once calisir) |

## Neden "model update" asamasi var?

Production'daki bir modelin en buyuk sorunu zamanla eskimesidir (veri kaymasi / concept drift). `update` asamasi bunu simule eder: elinizde zaten egitilmis bir model varken yeni etiketli veri geldiginde (`data/raw/new_data.csv`), model eski+yeni veriyle yeniden egitilir ve **egitim oncesi/sonrasi accuracy** hem `reports/update_comparison.json`'a hem MLflow'a loglanir. Boylece bir modelin ne zaman yeniden egitilmesi gerektigi somut sayilarla izlenebilir hale gelir.

## Kurulum ve Calistirma

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/Mac

pip install -r requirements.txt

# Tum pipeline'i bastan sona calistir (prepare -> train -> evaluate -> update -> report)
dvc repro

# Deneyleri MLflow arayuzunde incele
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Calistirma sonrasi uretilen dosyalar:

- `reports/metrics.json` — ilk egitimin accuracy'si
- `reports/eval.json` — tutulan test seti uzerinde confusion matrix + classification report
- `reports/update_comparison.json` — yeni veri sonrasi accuracy karsilastirmasi
- `reports/index.html` — hepsinin ozetlendigi rapor (Jenkins'te otomatik yayinlanir)
- `mlflow.db` / `mlartifacts/` — MLflow deney kayitlari (sqlite backend + artifact dosyalari)

## Testler

```bash
pytest -q
```

## CI/CD (Jenkins)

`Jenkinsfile`, her push'ta su adimlari otomatik calistirir: bagimlilik kurulumu → `pytest` → `dvc pull` → `dvc repro` → `dvc metrics diff` → HTML raporu Jenkins arayuzunde yayinlama → model ve MLflow artifact'lerini arsivleme.

## Proje Yapisi

```
├── data/raw/            # Ham veri (demo amacli repoya gomulu, kucuk veri seti)
├── data/processed/      # DVC pipeline ciktisi (train/test split)
├── src/                 # preprocess, train, evaluate, update, report script'leri
├── tests/               # pytest smoke testleri
├── params.yaml          # Tum pipeline parametreleri (tek kaynak)
├── dvc.yaml / dvc.lock  # Pipeline tanimi ve bagimlilik kilidi
├── Jenkinsfile          # CI/CD tanimi
└── requirements.txt
```

## Notlar

- Demo veri seti kucuk ve repoya dogrudan gomuludur; gercek bir kullanimda `data/raw/` DVC remote (S3/GDrive vb.) uzerinden versiyonlanir — `dvc.yaml` pipeline tanimi degismeden buyuk veri setlerine olceklenir.
- `params.yaml` icindeki `label_column`, tum script'lerde tek kaynaktan okunur; farkli bir veri setine gecerken sadece burasi degistirilir.

## Gelistirici

**Enes Cabbar AKCA**
Yapay Zeka ve Veri Muhendisligi, Ankara Universitesi
enesakca2940@gmail.com
