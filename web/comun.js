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

// Escribe un precio con separador de miles: 15230 -> "15.230 £"
// (En el paso 2 esta función convertirá a la moneda elegida)
function formatoPrecio(libras) {
  return formatoNumero(libras) + " £";
}

// Escribe un número con separador de miles: 96918 -> "96.918"
// (useGrouping "always" hace que 9700 salga como 9.700)
function formatoNumero(numero) {
  return numero.toLocaleString("es-ES", { useGrouping: "always" });
}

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
