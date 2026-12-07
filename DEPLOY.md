# Putting Rot Tit Mai? online (Streamlit Community Cloud, free)

## What goes online

- All the code, `data/` (except `detections_all.jsonl`), and `photo_sample/`.
- `photo_sample/` has one photo per camera per hour on Mon 31 Aug, with YOLO's boxes saved in
  `photo_sample/boxes.json`, so the online version doesn't need YOLO.
- `.gitignore` leaves out the 1.5 GB `cctv_images/` folder, the YOLO weights and old backups.
- `requirements.txt` only has what the dashboard needs. `requirements-full.txt` has everything,
  for re-running the pipeline on your own computer.

## 1. Put the folder on GitHub

Make an empty repository on github.com (for example `rot-tit-mai`, no README), then in this folder:

```
git init
git add .
git commit -m "Rot Tit Mai? dashboard"
git branch -M main
git remote add origin https://github.com/<your-user>/rot-tit-mai.git
git push -u origin main
```

Uploading through the GitHub website doesn't work well here: it takes at most 100 files at a time
and `photo_sample/` has about 1,300.

## 2. Deploy

1. Go to https://share.streamlit.io and sign in with GitHub.
2. **Create app**, and choose to deploy from a GitHub repository.
3. Repository: `<your-user>/rot-tit-mai`, branch `main`, main file `app.py`.
4. **Advanced settings** → Python 3.12.
5. **Deploy**. The first start takes a few minutes. You get a link like `https://rot-tit-mai.streamlit.app`.

After that, every `git push` updates the online version by itself.

## Good to know

- The online Camera page only has photos for Mon 31 Aug, one per hour. Other days show a short note.
- On your own computer, nothing changes: with `cctv_images/` present the app uses all the photos.
  To see what the online version looks like, set `RTM_PHOTO_SAMPLE=1` before `streamlit run app.py`.
- To rebuild the sample (for example after re-counting): `python make_photo_sample.py` (about 20 min).
- A free app goes to sleep when nobody has opened it for a while. Opening the link and clicking the
  wake-up button starts it again, so open it once before you present.
