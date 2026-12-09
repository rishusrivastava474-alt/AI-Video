# Space Consultant AI Studio - full code (frontend + backend, one Render service)

One Docker service builds the React frontend, then FastAPI serves both the website and the API.
No Netlify and no CORS setup needed.

## Deploy on Render (Blueprint)
1. Push this folder to a GitHub repo (the .gitignore keeps backend/.env out).
2. Create a free Postgres at https://neon.tech and copy its connection string.
3. Render -> New -> Blueprint -> pick the repo. It reads render.yaml. Fill in:
   - DATABASE_URL = the Neon connection string
   - LLM_BASE_URL, LLM_MODEL, LLM_API_KEY = an OpenAI-compatible text API (e.g. Groq or Gemini) for AI script writing. Optional: without it, users paste their own narration in Prompt to Video.
4. Wait for the Docker build (a few minutes), then open the service URL, create an account and make a video.
   Health check: /health

If Blueprint asks for a card, use New -> Web Service -> Runtime **Docker** instead (free), and add the same environment variables by hand. Leave Health Check Path empty.

## Run on your PC (Windows)
Double-click start-backend.bat, then start-frontend.bat, then open http://localhost:5173

## Features
- Prompt to Video: topic -> AI script -> cartoon pictures -> motion + transitions + AI voice, picture and voice in sync
- Multiple images (2-20) and single image modes with Zoom In / Zoom Out / Pan and 11 transitions
- AI voices (English + Hindi); the video length follows the script

## Notes
- Render free has very little CPU: video rendering is slow (minutes) and large jobs can fail. Use 720p and 3-5 scenes. Paid plans or the PC are much faster.
- Users and history live in Postgres (Neon). Pictures and videos are temporary on free Render: download videos right after they finish.
- Never commit real keys; use Render environment variables.

## Image service note (Prompt to Video)
The free Pollinations service allows one picture per ~45 seconds per server IP (and adds a small logo), so a 5-scene video spends
minutes waiting for pictures. For fast, reliable pictures set POLLINATIONS_API_KEY (enter.pollinations.ai, credit based)
or REPLICATE_API_TOKEN with IMAGE_PROVIDER=replicate (paid, Flux).

## Talking doctor (lip-sync)
Prompt to Video has a checkbox "Make the character speak": each scene becomes a clip where the face speaks the narration.
The single-image mode "Talking Avatar" does the same for one picture and your script.
Needs REPLICATE_API_TOKEN (paid, billed per second of video). Model: REPLICATE_TALKING_MODEL (default irulkenzei/musetalk).
Try a 1 scene / 10 second test first. Limit: TALKING_MAX_SECONDS (default 120).
