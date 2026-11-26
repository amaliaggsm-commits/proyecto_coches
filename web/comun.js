// =========================================================
// Funciones que usan todas las páginas
// =========================================================

// Pide datos a nuestra API y devuelve el JSON.
// Si la API responde con error, lanza el mensaje para enseñarlo en la página.
async function pedirApi(url) {
  const respuesta = await fetch(url);
  const datos = await respuesta.json();
  if (!respuesta.ok) {
    throw new Error(datos.detail || "Error al consultar la API");
  }
  return datos;
}

// Envía datos a la API con POST, PUT o DELETE (para las tasaciones guardadas)
async function enviarApi(url, metodo, datos) {
  const respuesta = await fetch(url, {
    method: metodo,
    headers: { "Content-Type": "application/json" },
    body: datos ? JSON.stringify(datos) : undefined,
  });
  const resultado = await respuesta.json();
  if (!respuesta.ok) {
    // Los errores de validación de FastAPI vienen como lista
    const detalle = Array.isArray(resultado.detail) ? "Revisa los datos del formulario" : resultado.detail;
    throw new Error(detalle || "Error al guardar");
  }
  return resultado;
}

// ---------- Moneda elegida por el usuario ----------
// Los precios de la API vienen siempre en libras. Aquí guardamos la moneda
// elegida y cuánto vale 1 libra en ella (lo da /api/monedas).
let monedaActual = { codigo: "GBP", simbolo: "£", tipo: 1 };
let fuenteTipos = "";

// Rellena el selector de moneda de la cabecera. Se llama al abrir cada página.
async function prepararMoneda() {
  const datos = await pedirApi("/api/monedas");
  fuenteTipos = datos.fuente;

  // La moneda elegida se recuerda en el navegador (por defecto, euros)
  const guardada = localStorage.getItem("moneda") || "EUR";
  monedaActual = datos.monedas.find(m => m.codigo === guardada) || datos.monedas[0];

  const select = document.getElementById("moneda");
  rellenarSelect(select, datos.monedas.map(m => ({ valor: m.codigo, texto: `${m.codigo} (${m.simbolo})` })));
  select.value = monedaActual.codigo;

  // Al cambiar de moneda, la guardamos y recargamos la página
  select.addEventListener("change", () => {
    localStorage.setItem("moneda", select.value);
    location.reload();
  });
}

// Convierte un precio en libras a la moneda elegida y lo escribe bonito:
// 15230 libras -> "18.196 €"
function formatoPrecio(libras) {
  const valor = Math.round(libras * monedaActual.tipo);
  return formatoNumero(valor) + " " + monedaActual.simbolo;
}

// Lo contrario: pasa una cantidad en la moneda elegida a libras (para los filtros)
function aLibras(cantidad) {
  return Math.round(cantidad / monedaActual.tipo);
}

// Escribe un número con separador de miles: 96918 -> "96.918"
// (useGrouping "always" hace que 9700 salga como 9.700)
function formatoNumero(numero) {
  return numero.toLocaleString("es-ES", { useGrouping: "always" });
}

// Nombres completos de las marcas (en el dataset vienen abreviadas)
const NOMBRES_MARCAS = {
  audi: "Audi", bmw: "BMW", ford: "Ford", hyundi: "Hyundai", merc: "Mercedes-Benz",
  skoda: "Skoda", toyota: "Toyota", vauxhall: "Vauxhall", vw: "Volkswagen",
};

// Traducciones de los valores del dataset, que vienen en inglés
const TRANSMISIONES = { "Manual": "Manual", "Semi-Auto": "Semiautomático", "Automatic": "Automático" };
const COMBUSTIBLES = { "Petrol": "Gasolina", "Diesel": "Diésel", "Hybrid": "Híbrido" };

// Rellena un <select> con opciones. "opciones" es una lista de {valor, texto}
function rellenarSelect(select, opciones, textoInicial) {
  select.innerHTML = "";
  if (textoInicial) {
    select.innerHTML = `<option value="">${textoInicial}</option>`;
  }
  for (const opcion of opciones) {
    select.innerHTML += `<option value="${opcion.valor}">${opcion.texto}</option>`;
  }
}

// Carga las marcas en un <select> desde /api/marcas
async function cargarMarcas(select, textoInicial) {
  const marcas = await pedirApi("/api/marcas");
  marcas.sort((a, b) => a.nombre.localeCompare(b.nombre));
  rellenarSelect(select, marcas.map(m => ({ valor: m.id, texto: m.nombre })), textoInicial);
}
