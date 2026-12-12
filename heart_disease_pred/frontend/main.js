// ===== common code used on every page =====

// mobile menu button
var menuBtn = document.getElementById("menuBtn");
var navLinks = document.getElementById("navLinks");
if (menuBtn) {
  menuBtn.addEventListener("click", function () {
    navLinks.classList.toggle("open");
  });
}

// highlight the current page in the navbar
var currentPage = location.pathname.split("/").pop() || "index.html";
document.querySelectorAll(".nav-links a").forEach(function (link) {
  if (link.getAttribute("href") === currentPage) {
    link.classList.add("active");
  }
});

// footer year
var yearSpan = document.getElementById("year");
if (yearSpan) yearSpan.innerText = new Date().getFullYear();
