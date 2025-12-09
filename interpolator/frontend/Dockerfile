# interpolator/frontend/Dockerfile

# -------- Builder stage --------
FROM node:22-alpine AS builder

WORKDIR /app

# copy package.json / package-lock.json for installing dependencies
COPY package.json package-lock.json ./
RUN npm ci


COPY . .

# Production Build
RUN npm run build

# -------- Runner stage --------
FROM node:22-alpine AS runner

WORKDIR /app

ENV NODE_ENV=production
ENV NEXT_TELEMETRY_DISABLED=1

# Copy the files required for operation
COPY --from=builder /app/public ./public
COPY --from=builder /app/.next ./.next
COPY --from=builder /app/node_modules ./node_modules
COPY --from=builder /app/package.json ./package.json

EXPOSE 3000

# Corresponding to “start”: “next start” in package.json
CMD ["npm", "start"]
