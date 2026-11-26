/**
 * Clips the weather canvas to India, and names a click from the state polygons.
 * Canvas row 0 is north. Bounds match INDIA_GRID.bounds (65–101°E, 6–38°N).
 */

import { CANVAS_H, CANVAS_W } from '@/engine/gridColorEngine';
import { INDIA_GRID } from '@/lib/constants';

export const INDIA_CITIES: readonly { name: string; lon: number; lat: number }[] = [
  { name: 'New Delhi', lon: 77.209, lat: 28.614 },
  { name: 'Mumbai', lon: 72.878, lat: 19.076 },
  { name: 'Bengaluru', lon: 77.595, lat: 12.972 },
  { name: 'Chennai', lon: 80.271, lat: 13.083 },
  { name: 'Kolkata', lon: 88.364, lat: 22.573 },
  { name: 'Hyderabad', lon: 78.487, lat: 17.385 },
  { name: 'Ahmedabad', lon: 72.571, lat: 23.023 },
  { name: 'Bhubaneswar', lon: 85.825, lat: 20.296 },
  { name: 'Guwahati', lon: 91.736, lat: 26.145 },
  { name: 'Srinagar', lon: 74.797, lat: 34.084 },
];

interface PreparedPlace {
  name: string;
  box: [number, number, number, number];
  polygons: number[][][][];
}

const { lonMin, lonMax, latMin, latMax } = INDIA_GRID.bounds;

function project(lon: number, lat: number): [number, number] {
  const x = ((lon - lonMin) / (lonMax - lonMin)) * CANVAS_W;
  const y = ((latMax - lat) / (latMax - latMin)) * CANVAS_H;
  return [x, y];
}

function drawRings(
  ctx: CanvasRenderingContext2D,
  rings: number[][][],
): void {
  ctx.beginPath();
  for (const ring of rings) {
    for (let i = 0; i < ring.length; i++) {
      const [x, y] = project(ring[i][0], ring[i][1]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
  }
  ctx.fill('evenodd');
}

function asPolygons(geometry: GeoJSON.Geometry): number[][][][] {
  if (geometry.type === 'Polygon') return [geometry.coordinates];
  if (geometry.type === 'MultiPolygon') return geometry.coordinates;
  return [];
}

/** Soft alpha mask of the national outline. 255 = inside India. */
export function rasterizeIndiaMask(fc: GeoJSON.FeatureCollection): Uint8Array {
  const paint = document.createElement('canvas');
  paint.width = CANVAS_W;
  paint.height = CANVAS_H;
  const ctx = paint.getContext('2d');
  if (!ctx) return new Uint8Array(CANVAS_W * CANVAS_H);

  const national = fc.features.filter((feature) => feature.properties?.kind === 'national');
  const features = national.length > 0 ? national : fc.features;
  ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);
  ctx.fillStyle = '#ffffff';
  for (const feature of features) {
    if (!feature.geometry) continue;
    for (const polygon of asPolygons(feature.geometry)) drawRings(ctx, polygon);
  }

  const soft = document.createElement('canvas');
  soft.width = CANVAS_W;
  soft.height = CANVAS_H;
  const softCtx = soft.getContext('2d');
  if (!softCtx) return new Uint8Array(CANVAS_W * CANVAS_H);
  softCtx.filter = 'blur(2px)';
  softCtx.drawImage(paint, 0, 0);
  const image = softCtx.getImageData(0, 0, CANVAS_W, CANVAS_H);
  const alpha = new Uint8Array(CANVAS_W * CANVAS_H);
  for (let i = 0; i < alpha.length; i++) alpha[i] = image.data[i * 4 + 3];
  return alpha;
}

/** Cosine fade over the outer 8% so a basin field has no hard rectangle. */
export function buildEdgeFade(): Uint8Array {
  const out = new Uint8Array(CANVAS_W * CANVAS_H);
  const marginX = CANVAS_W * 0.08;
  const marginY = CANVAS_H * 0.08;
  const fade = (distance: number, margin: number) => (
    distance >= margin ? 1 : 0.5 - 0.5 * Math.cos(Math.PI * (distance / margin))
  );
  for (let y = 0; y < CANVAS_H; y++) {
    const fy = fade(Math.min(y, CANVAS_H - 1 - y), marginY);
    for (let x = 0; x < CANVAS_W; x++) {
      const fx = fade(Math.min(x, CANVAS_W - 1 - x), marginX);
      out[y * CANVAS_W + x] = Math.round(Math.min(fx, fy) * 255);
    }
  }
  return out;
}

function ringBox(rings: number[][][]): [number, number, number, number] {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const ring of rings) {
    for (const point of ring) {
      if (point[0] < minX) minX = point[0];
      if (point[1] < minY) minY = point[1];
      if (point[0] > maxX) maxX = point[0];
      if (point[1] > maxY) maxY = point[1];
    }
  }
  return [minX, minY, maxX, maxY];
}

function containsRing(ring: number[][], lon: number, lat: number): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0];
    const yi = ring[i][1];
    const xj = ring[j][0];
    const yj = ring[j][1];
    const intersect = ((yi > lat) !== (yj > lat))
      && (lon < ((xj - xi) * (lat - yi)) / ((yj - yi) || 1e-12) + xi);
    if (intersect) inside = !inside;
  }
  return inside;
}

export function preparePlaces(fc: GeoJSON.FeatureCollection): PreparedPlace[] {
  const places: PreparedPlace[] = [];
  for (const feature of fc.features) {
    if (feature.properties?.kind !== 'state' || !feature.geometry) continue;
    const name = String(feature.properties.name ?? '');
    if (!name) continue;
    const polygons = asPolygons(feature.geometry);
    if (polygons.length === 0) continue;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const polygon of polygons) {
      const box = ringBox(polygon);
      if (box[0] < minX) minX = box[0];
      if (box[1] < minY) minY = box[1];
      if (box[2] > maxX) maxX = box[2];
      if (box[3] > maxY) maxY = box[3];
    }
    places.push({ name, box: [minX, minY, maxX, maxY], polygons });
  }
  return places;
}

export function placeName(places: readonly PreparedPlace[], lon: number, lat: number): string {
  for (const place of places) {
    const [minX, minY, maxX, maxY] = place.box;
    if (lon < minX || lon > maxX || lat < minY || lat > maxY) continue;
    for (const polygon of place.polygons) {
      if (polygon.length === 0 || !containsRing(polygon[0], lon, lat)) continue;
      let inHole = false;
      for (let h = 1; h < polygon.length; h++) {
        if (containsRing(polygon[h], lon, lat)) inHole = true;
      }
      if (!inHole) return place.name;
    }
  }
  let best = INDIA_CITIES[0];
  let bestD = Infinity;
  for (const city of INDIA_CITIES) {
    const d = (city.lon - lon) ** 2 + (city.lat - lat) ** 2;
    if (d < bestD) {
      bestD = d;
      best = city;
    }
  }
  return bestD < 4 ? best.name : 'India';
}

export function cityCollection(): GeoJSON.FeatureCollection {
  return {
    type: 'FeatureCollection',
    features: INDIA_CITIES.map((city) => ({
      type: 'Feature',
      properties: { name: city.name },
      geometry: { type: 'Point', coordinates: [city.lon, city.lat] },
    })),
  };
}
