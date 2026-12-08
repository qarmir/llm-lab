FROM node:22-bookworm-slim AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY index.html tsconfig.json vite.config.mjs proxy.mjs ./
COPY src/ src/
RUN npm run build

FROM node:22-bookworm-slim
WORKDIR /app
COPY --from=build /app/dist/ dist/
COPY server.mjs proxy.mjs ./
USER node
CMD ["node", "server.mjs"]
