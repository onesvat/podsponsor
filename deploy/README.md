# Audiobookshelf ve PodSponsor

HTPC’deki `podsponsor.service`, beş dakikada bir Audiobookshelf’in indirilmiş bölümlerini ve podcast etiketlerini okur. Etiketler hangi işlemlerin uygulanacağını belirler: `podsponsor` hem kırpma hem özeti açar; `podsponsor-cut` ve `podsponsor-summary` özellikleri bağımsız olarak açar.

| Podcast | Etiket | İşlem |
| --- | --- | --- |
| Podcast A | `podsponsor` | Kırpma + özet |
| Podcast B | `podsponsor-summary` | Yalnızca özet |
| Podcast C | `podsponsor-cut` | Yalnızca kırpma |

## Kurulum ve pilot

HTPC’de bu depoyu `~/Code/podsponsor` altında tutun. `uv sync --locked --no-default-groups` yalnızca servis bağımlılıklarını kurar. Manuel komut için olağan `uv sync --locked` yerel WhisperX bağımlılıklarını da kurar.

`config.example.yaml` dosyasındaki `service` bölümünü `~/.config/podsponsor/config.yaml` içine alın. Ayrı bir Audiobookshelf API anahtarını `~/.config/podsponsor/audiobookshelf.token` dosyasında saklayın ve izinlerini `0600` yapın. Tarama için yönetici yetkisi gerekir. Whisper modeli ve SSH port eşlemesi örnekteki gibi yapılandırılabilir. `staging_dir` kütüphanenin dışında, bölüm dosyalarıyla aynı dosya sisteminde olmalı.

LLM sağlayıcısının anahtarı `api_key_file` ile ayrı bir dosyadan okunabilir. Bir sağlayıcıyı belirli podcastlerle sınırlamak için sağlayıcı ayarında `podcast_ids` listesine Audiobookshelf podcast kimliklerini girin. `enabled: false` bir sağlayıcıyı ayarda tutar ama hiç çağırmaz.

**Yerel model (LM Studio)**

Asıl sağlayıcı, masaüstündeki LM Studio’da `qwen/qwen3.8-27b` modelidir. Servis modeli yüklemez; LM Studio ilk istekte modeli kendi varsayılan ayarıyla yükler ve bir saat boşta kalınca kaldırır. Bu varsayılan, masaüstünde `~/.lmstudio/.internal/user-concrete-model-default-config/qwen/qwen3.8-27b.json` dosyasındadır:

```json
{"preset": "", "operation": {"fields": []}, "load": {"fields": [
  {"key": "llm.load.contextLength", "value": 65536},
  {"key": "llm.load.numParallelSessions", "value": 1},
  {"key": "llm.load.llama.flashAttention", "value": true},
  {"key": "llm.load.llama.kCacheQuantizationType", "value": {"checked": true, "value": "q8_0"}},
  {"key": "llm.load.llama.vCacheQuantizationType", "value": {"checked": true, "value": "q8_0"}}]}}
```

Bu ayarla model, Whisper sunucusuyla birlikte 24 GB VRAM’li bir GPU’da yaklaşık 23,5 GB kullanır. Varsayılan dört paralel oturumla 64 bin bağlam belleğe sığmaz. Uzun bölümler yaklaşık 40 bin token tutabilir.

**Salt okunur envanter**

```bash
cd ~/Code/podsponsor
.venv/bin/python podsponsor_service.py --config ~/.config/podsponsor/config.yaml --audit
```

## Kopya bölümler

Audiobookshelf’te aynı bölüm üç yoldan ikinci kez kaydedilmişti:

1. `GET /api/podcasts/<id>/checknew` yeni bölümleri bulur **ve indirir**. Ardından aynı bölümleri `POST /api/podcasts/<id>/download-episodes` ile göndermek her bölümü `(uuid)` ekli adla ikinci kez indirir. Yalnızca `checknew` kullanın.
2. Bir bölüm API ile `hard=1` olmadan silinirse dosya diskte kalır ve sonraki tarama onu RSS’siz yeni bölüm olarak geri ekler.
3. Yerinde yeniden yazılan bir dosya, öğenin `libraryFiles` listesine iki kez girebilir. Tarama bundan, RSS’li bir bölümün kullandığı dosya için RSS’siz ikinci bir bölüm üretir ve dosyanın etiketlerinden başlığı ve açıklamayı yeniden okuyarak özeti silebilir. Bu kayıt API ile silinirse paylaşılan dosyanın girdisi de silinir ve sonraki tarama kaydı yeniden oluşturur.

Servis, RSS’li bir bölümle aynı başlığı taşıyan RSS’siz bölümü işlemez ve “Yinelenen kayıt” incelemesine bırakır. Temizlik için iki araç vardır; ikisi de `--apply` olmadan yalnızca rapor verir ve servis dururken çalıştırılmalıdır:

```bash
# Aynı başlıklı RSS’li ve RSS’siz kayıt çifti: RSS’li kayıt kalır. Eski kesici RSS kopyasından
# belirgin biçimde daha çok ses kesmişse diğer kopyanın sesi RSS kaydının dosya adına taşınır.
# Ayrılan dosyalar silinmez, kütüphane dışındaki çöp klasörüne taşınır.
PYTHONPATH=. .venv/bin/python deploy/dedupe_episodes.py --config ~/.config/podsponsor/config.yaml \
  --database /path/to/audiobookshelf/config/absdatabase.sqlite \
  --queue ~/.local/state/podsponsor/queue.sqlite --trash /path/to/.podsponsor-trash

# Çift libraryFiles girdileri ve RSS’li bir bölümle aynı dosyayı gösteren RSS’siz bölümler.
# Audiobookshelf konteynerini kısa süre durdurur ve veritabanının yedeğini alır.
python3 deploy/abs_repair_library_files.py \
  --database /path/to/audiobookshelf/config/absdatabase.sqlite \
  --backup-dir /path/to/.podsponsor-trash
```

**Pilot**

`service.pilot_episode` değerini seçilen Audiobookshelf bölüm kimliğiyle doldurun ve `service.archive` ayarını `false` tutun. `--preview EPISODE` mevcut transkript üzerinde kesim adaylarını gösterir. LLM masaüstündeyse ön izleme sırasında ilgili SSH portu erişilebilir olmalı.

```bash
install -m 644 deploy/podsponsor.service ~/.config/systemd/user/podsponsor.service
systemctl --user daemon-reload
systemctl --user enable --now podsponsor.service
journalctl --user -u podsponsor.service -f
```

Ses değişiminden sonra Audiobookshelf’te oynatmayı, ileri sarmayı, sürenin değiştiğini, aynı bölüm ve dinleme kaydının durduğunu ve açıklamada tek özet olduğunu kontrol edin. RSS kontrolü ve servis yeniden başlatması sonrasında aynı bölümün tek kayıt ve tek özetle kaldığını doğrulayın.

Pilot sırasında doğrulanan reklam ve jingle kesitlerinin referanslarını `service.acoustic_references` ile gösterilen JSON dosyasına alın. Her kayıtta `name`, `kind` (`ad` veya `jingle`), saniye cinsinden `duration` ve `podsponsor_media.fingerprint` çıktısı `fingerprint` bulunur. Jingle, tek başına kesim üretmez.

Yalnızca özet etiketli bir podcastte pilotu yürütürken öncesi ve sonrası SHA-256 özetlerini karşılaştırın. Arşivi başlatmak için `pilot_episode` satırını kaldırın, `archive: true` ayarlayın ve servisi yeniden başlatın.

## YouTube oynatma listeleri

`service.youtube.playlists` altında tanımlanan YouTube oynatma listeleri `podsponsor.service` tarafından periyodik olarak (`interval_hours`, varsayılan 6 saat) yalnızca ses (`.mp3`) biçiminde `library_roots` içindeki ilgili klasöre indirilir. İndirme geçici olarak `staging_dir/youtube` altında yapılır; yalnızca tamamlanan MP3 dosyaları podcast klasörüne taşınır.

- İndirilen video kimlikleri `~/.local/state/podsponsor/youtube-archive.txt` dosyasında tutulur; böylece sonraki kontrollerde yalnızca yeni eklenen videolar indirilir ve silinen bölümler tekrar çekilmez.
- `language: tr` (varsayılan) ile YouTube başlık ve açıklamaları Türkçe çekilir.
- Yeni dosya indiğinde Audiobookshelf podcast kütüphanesi taranır ve listede tanımlı `tags` (ör. `podsponsor-summary`) ilgili podcast öğesine otomatik eklenir.
- Elle hemen çalıştırmak için:

```bash
cd ~/Code/podsponsor
.venv/bin/python podsponsor_service.py --config ~/.config/podsponsor/config.yaml --sync-youtube
```

## Home Assistant

`podsponsor-ha-automations.yaml` dosyasını Home Assistant deposundaki `otomasyon/podsponsor.yaml` yoluna kopyalayın ve `notify.mobile_app_your_phone` yerine kendi bildirim servisinizi yazın. Paneldeki `sensor.podsponsor_*` satırları için yerel `deploy/local/home-assistant-panel.patch` yamasını aynı depoda uygulayın (bu dizin depoya eklenmez). Yapılandırma kontrolünden sonra otomasyonları yeniden yükleyin. Durum ve MQTT keşif ayarları ilk yayınla görünür. Telefon bildirimi, son durum yayını 15 dakikayı geçtiğinde veya bekleyen yeni bölümün yaşı 24 saate ulaştığında tetiklenir.

## Telefon erişimi

HTPC’nin Cloudflare tünel ayarına `audiobookshelf.example.com` → `http://127.0.0.1:13378` rotasını ekleyin (yerel yama: `deploy/local/audiobookshelf-ingress.patch`). Ardından HTPC’nin mevcut `scripts/cloudflared-ingress/ingress.py` aracını önce kuru çalıştırın. Çıktı yalnızca bu rotayı ve ona ait DNS kaydını eklemeli.

`cloudflare-header-rule.py`, yalnızca Audiobookshelf alan adına uygulanan IP başlığı kuralını doğrular. Kural yoksa `--apply` ile eklenebilir. Alan adı `--host audiobookshelf.example.com`, bölge kimliği `--zone` ile verilir. Bunun için ilgili alanda Zone Transform Rules Write yetkili anahtar gerekir. Cloudflare, kaldırılan `X-Forwarded-For` başlığını kendi gördüğü istemci IP’siyle yeniden ekler. [Cloudflare başlık kuralları](https://developers.cloudflare.com/rules/transform/request-header-modification/)

Kural etkin ve doğrulanmışsa tünel değişikliğini HTPC’nin mevcut aracıyla uygulayın. Mobil veriden HTTPS, anonim kütüphane isteğinde `401`, gerçek istemci IP’sine göre `429`, uygulamada giriş, özet, oynatma ve ileri sarma kontrol edilir.

## Geri alma

Otomasyonu durdurmak için `systemctl --user disable --now podsponsor.service` komutunu kullanın. Gerekirse özgün ses, kullanıcı isteğiyle RSS ses adresinden tekrar indirilir. Açık dosya değişimlerinin durumu SQLite kaydında, özetler `~/.local/state/podsponsor/summaries` dizinindedir. Dış erişimi kapatmak için yalnızca Audiobookshelf tünel rotasını ve ona ait DNS kaydını kaldırın.
