# Instagram Reels Full Automation & Old Page Revival Playbook

This guide covers two things end-to-end:
1. **Zero-Manual, Zero-Expiry Instagram Reels Automation** wired straight into `auto-recap-studio` (`pipeline/instagram_publisher.py` + GitHub Actions).
2. **Old Instagram Page Revival & Rebrand Playbook** — safely replacing your old page's name, branding, and content with your new Kiko 2.0 3D movie commentary channel without triggering Instagram spam filters or shadowbans.

---

## Part 1: 5-Minute One-Time Setup for Never-Expiring Instagram Automation

Meta offers **two** official token architectures. **Use Path A (Meta System User Token)** — it literally **never expires** (`expires_at: 0`), supports direct binary MP4 uploads (`rupload.facebook.com`, **no Cloudflare R2/S3 hosting needed**), and requires **zero manual renewal ever**.

### Step 1: Convert & Link Your Old Instagram Page (2 minutes)
1. Open the Instagram app on your old account → **Settings & privacy** → **Account type and tools** → **Switch to professional account** → choose **Creator** or **Business** (Category: *Digital Creator* or *Movie/Entertainment*).
2. Link it to a **Facebook Page** (create a new matching Facebook Page with your new channel name if you don't have one yet):
   - Instagram App → **Edit profile** → **Page** → **Connect or create** → link your Facebook Page.

### Step 2: Create Your Never-Expiring Meta System User Token (3 minutes)
1. Go to [developers.facebook.com](https://developers.facebook.com/) → **My Apps** → **Create App** → choose **Other** → **Business** → name it e.g. `Kiko Studio Publisher`.
2. In your App Dashboard → **Add Product** → add **Instagram** (Instagram Graph API).
3. Go to [business.facebook.com/settings](https://business.facebook.com/settings/) (**Meta Business Settings**):
   - **Accounts → Pages**: ensure your linked Facebook Page is listed.
   - **Accounts → Instagram Accounts**: ensure your Instagram Professional Account is connected.
   - **Users → System Users → Add**:
     - Name: `auto-recap-bot`, Role: **Admin** (or Employee).
   - Click **Assign Assets** on `auto-recap-bot`:
     - **Pages** → select your Facebook Page → toggle **Full Control / Manage Page**.
     - **Apps** → select `Kiko Studio Publisher` → toggle **Full Control / Manage App**.
     - **Instagram Accounts** → select your IG account → toggle **Full Control**.
   - Click **Generate New Token**:
     - Select your App (`Kiko Studio Publisher`)
     - Expiration: **Never**
     - Scopes / Permissions:
       - `instagram_basic`
       - `instagram_content_publish`
       - `instagram_manage_comments` *(required for auto first-comment on Reels; use `instagram_business_manage_comments` for Instagram-Login `IG...` tokens)*
       - `pages_show_list`
       - `pages_read_engagement`
   - Copy the generated token (`EAA...`) — this is your **`IG_ACCESS_TOKEN`**.
   - *(For **YouTube auto first-comments**, mint `YT_REFRESH_TOKEN` with BOTH `https://www.googleapis.com/auth/youtube.upload` AND `https://www.googleapis.com/auth/youtube.force-ssl`.)*

### Step 3: Get Your Numeric `IG_USER_ID` (30 seconds)
In [Meta Graph API Explorer](https://developers.facebook.com/tools/explorer/) (paste your token) or via curl with header auth:
```bash
curl -H "Authorization: Bearer YOUR_TOKEN" \
  "https://graph.facebook.com/v22.0/me/accounts?fields=name,instagram_business_account{id,username}"
```
Copy the numeric `instagram_business_account.id` (e.g. `17841400001234567`) — this is your **`IG_USER_ID`**.

### Step 4: Add Secrets to GitHub (`iizzii/auto-recap-studio`)
Go to **GitHub Repo → Settings → Secrets and variables → Actions → New repository secret**:

| Secret Name | Required? | Purpose |
| :--- | :--- | :--- |
| `IG_USER_ID` | **Required** | Numeric Instagram Business/Creator ID (e.g. `178414...`). |
| `IG_ACCESS_TOKEN` | **Required** | Never-expiring System User Token (`EAA...`) OR 60-day token. |
| `META_APP_ID` | Optional (Recommended) | Enables `/debug_token` health checks & automatic 60-day token exchange. |
| `META_APP_SECRET` | Optional (Recommended) | Enables `/debug_token` & `fb_exchange_token` auto-revival. |
| `GH_SECRETS_PAT` | Optional (for 60-day tokens) | Fine-grained GitHub PAT scoped **ONLY** to `iizzii/auto-recap-studio` with `Secrets: Read and write` so `Instagram Token Keeper` auto-writes refreshed tokens back to `IG_ACCESS_TOKEN`. |

### Step 5: Verify With 1 Click
1. Open **Actions → Instagram Token Keeper (Auto-Revive & Health Check) → Run workflow**.
2. It verifies your token, confirms `system_user_never_expiring` (or auto-refreshes a 60-day token), and pings your Telegram bot if anything ever needs attention.
3. From then on:
   - **Token Keeper Cron** runs automatically **every 10 days** (`0 4 */10 * *`).
   - **Publishing** is 100% automated via `publish_target`:
     - `instagram` → Direct Resumable Reels Upload to Instagram only.
     - `youtube_and_instagram` → YouTube (private) + Instagram Reels + Telegram.
     - `all_socials` → YouTube (public if approved, else private) + Instagram Reels + Telegram.

---

## Part 2: Old Instagram Page Revival & Rebrand Playbook

Replacing an old Instagram account's name and niche works **far better** than starting from 0 followers — *if* you avoid the 3 mistakes that trigger Instagram's automated trust drop.

### 1. Archive Old Content — NEVER Bulk-Delete!
- **DO NOT delete 20+ old posts in one day.** Mass-deleting triggers Instagram's hacked-account / spam heuristics and resets engagement history signals.
- **DO Archive old posts instead** (Post `•••` → **Archive**, or **Profile → Menu `≡` → Your activity → Photos and videos → Posts → Select → Archive** in batches of 15–20 over 2 days).
  - Your public grid becomes **100% clean immediately**.
  - Account age, historical trust signals, and past reach metadata stay intact.
- Remove old Story Highlights that no longer match your movie-commentary niche.

### 2. Rebrand Profile Identity to Match YouTube
Keep your handle, display name, and avatar **100% identical** across YouTube & Instagram so cross-platform viewers recognize Kiko instantly:
- **Username (`@handle`):** Match your YouTube handle (short, easy to type, avoid excessive underscores/numbers; e.g. `@kikorecaps` or `@youryoutubechannel`). Note: changing username on an old account is normal, just avoid changing it more than once in 14 days.
- **Name Field (Searchable SEO — 30 chars max):** Put your brand + primary search keyword so Instagram Search indexes you:
  - Example: `Kiko Recaps | Movie Reactions` or `[Your Channel] • 3D Recaps`
- **Bio Template (3 crisp lines, zero fluff):**
  ```text
  🐱 Kiko reacts live to wild animated & indie films
  🎬 3-Part Story Breakdowns • New Reels Daily
  👇 Full uncut series & Parts 1–3 on YouTube
  ```
- **Website Link:** Paste your YouTube channel link directly in the Profile Link slot.
- **Profile Picture (Avatar):** Use a high-contrast close-up of **Kiko 2.0** (`assets/host/sprites/smug_closed.png` or `hyped_open.png`) composited over the Studio 2.0 cinema room (`assets/host/booths/horror_comedy.png`) so the bright orange tabby face + headphones + glowing cinema background pops even in a 40px comment bubble!
- **3 Clean Story Highlights (after Week 1):** `🎬 Series`, `🐱 Kiko`, `📺 YouTube`.

### 3. Don't Touch Inactive Followers
- Do **NOT** use third-party "ghost follower remover" apps (instant shadowban/API lock).
- Simply ignore old inactive followers — Instagram Reels distributes primarily to **non-followers** based on **3-second hook hold rate, average watch time, replays, and shares**. New Reels will retrain your audience graph organically within 5–10 posts.

---

## Part 3: 14-Day Algorithm Re-Training & Warmup Schedule

| Days | Action | Why It Works |
| :--- | :--- | :--- |
| **Day 1** | Switch to Professional Account, link Facebook Page, archive first batch of old posts, update **Avatar + Bio + Name + Handle** in one clean edit. | Signals a clean, legitimate creator rebrand rather than suspicious repetitive edits. |
| **Day 2** | Archive remaining old posts; spend **10–15 min** organically watching, liking, and commenting on 8–10 movie-recap / animated-shorts Reels in your new niche. | Re-seeds your account's interest graph before your first new Reel drops. |
| **Day 3** | Wire `IG_USER_ID` + `IG_ACCESS_TOKEN` secrets in GitHub and run **Instagram Token Keeper** workflow (`verify`). | Confirms zero-expiry API publishing is live before posting. |
| **Day 4** | Publish ***Sprite Fright* Part 1/3** to Instagram Reels (`publish-instagram` or `render_series.yml` with `publish_target=all_socials`). Pin a comment: *"Part 2 drops tomorrow — follow so you don't miss what the Elder does next!"* | High comment + follow intent signals tell Instagram Reels who your new audience is. |
| **Day 5** | Share Part 1 Reel to your Instagram Story with a **Poll sticker** (*"Would you survive these woods? 😱 / Easy 😂"*). Publish ***Sprite Fright* Part 2/3** 24h after Part 1. | Story polls wake up dormant followers and drive replays back to the Reel. |
| **Day 6** | Publish ***Sprite Fright* Part 3/3**. Pin all 3 parts as a clean 3-tile row at the top of your new profile grid! | First-time visitors immediately see a cohesive, bingeable 3-part 3D cinema studio grid. |
| **Days 7–14** | Enable **1 Reel/day** cadence via `daily_publisher.yml` / `render_series.yml` with `publish_target=all_socials` (simultaneous YouTube Shorts + Instagram Reels + Telegram). | Consistent daily uploads lock in the new movie-commentary audience profile within 2 weeks. |

### Reels Best Practices Already Built Into `auto-recap-studio`
- **Format:** `1080x1920`, `30 fps`, H.264 `yuv420p`, AAC `48kHz` stereo, `+faststart` (`moov` atom at front — passes Meta's `rupload.facebook.com` validator cleanly).
- **Duration:** `~90–105s` per part (well inside Meta's 3s–15min Reels API limit and optimal for high watch-time completion).
- **Hashtags:** Automatically trimmed to **3–5 focused niche hashtags** (`max_hashtags: 5` in `config.yaml`) — Instagram's 2025/2026 ranking penalizes 25–30 spam hashtags.
- **Safe Zone:** Top headline, centered movie, `MarginV=775` gold/white pop captions, and Studio 2.0 Kiko booth stay cleanly inside Instagram Reels' non-obscured viewport!

---

## Part 4: Security Verification Checklist

- [x] **No tokens in URLs:** All Graph API requests use `Authorization: Bearer <token>` (or `OAuth <token>` on `rupload.facebook.com`) and `POST` form bodies (`fb_exchange_token`, `debug_token` via `method=get`).
- [x] **Zero secret logging:** `_redact_secrets()` strips tokens/app secrets from all log lines and raised error messages.
- [x] **SSRF allow-list:** `_validate_meta_url()` permits HTTPS **only** to `graph.facebook.com`, `graph.instagram.com`, and `rupload.facebook.com`.
- [x] **File validation:** `_validate_mp4_file()` enforces regular file check, `<= 1 GB` cap, and ISO BMFF `ftyp` magic bytes before streaming bytes.
- [x] **Least-privilege secret rotation:** `persist_github_secret()` validates repo/secret names against strict regexes and passes the refreshed token strictly via `stdin` to `gh secret set` (never on process command line).
