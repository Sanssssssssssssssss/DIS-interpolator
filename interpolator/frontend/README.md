# CX272 Interpolator Frontend

This is the Next.js frontend for the CX272 Interpolator workflow. It provides a small guided UI for uploading a 5D dataset, training the backend model, and requesting predictions.

## Routes

- `/`: project overview and backend status
- `/upload`: dataset upload flow
- `/train`: model configuration and training
- `/predict`: inference form for new 5D inputs

## Local Development

```bash
cd interpolator/frontend
npm install
echo NEXT_PUBLIC_BACKEND_URL=http://127.0.0.1:8000 > .env.local
npm run dev
```

Open `http://localhost:3000` after the development server starts.

## Environment Variable

- `NEXT_PUBLIC_BACKEND_URL`: backend base URL used by the frontend

Example `.env.local`:

```bash
NEXT_PUBLIC_BACKEND_URL=http://127.0.0.1:8000
```

## Docker

The recommended way to run the frontend is from the repository root with Docker Compose:

```bash
docker compose up --build
```

That starts this app on `http://localhost:3000` together with the FastAPI backend.
