# The `:authoryear` style of DocumenterCitations, with every initial of a
# first or middle name kept in the references list. The built-in style keeps
# only the first character of the whole middle-name string, so `Koopman, P. A.
# R.` would print as "Koopman, P. A.". In-text citations print surnames only and
# are left to the built-in style.

import DocumenterCitations

# The given name is converted from TeX first, as the built-in `_initial` does, so
# that `{\AA}se` gives "Å." rather than "A.". `tex_to_markdown` also returns the
# name in composed Unicode form, so an accented initial stays one character.
function _initials(given)
    initials = String[]
    for word in split(DocumenterCitations.tex_to_markdown(given))
        parts = split(word, "-")
        letters = [string(part[findfirst(isletter, part)], ".") for part in parts if any(isletter, part)]
        isempty(letters) || push!(initials, join(letters, "-"))
    end
    return join(initials, "\u00A0")
end

# Rebuilds a name with its surname and every initial in the surname field, which
# the built-in `:lastfirst` formatting prints unchanged when no given name is
# left.
function _name_with_initials(name)
    surname = join(filter(!isempty, [name.particle, name.last, name.junior]), "\u00A0")
    initials = _initials(join([name.first, name.middle], " "))
    isempty(initials) || (surname *= ",\u00A0" * initials)
    return typeof(name)("", surname, "", "", "")
end

function _with_initials(entry)
    fields = map(fieldnames(typeof(entry))) do field
        value = getfield(entry, field)
        field in (:authors, :editors) ? _name_with_initials.(value) : value
    end
    return typeof(entry)(fields...)
end

function DocumenterCitations.format_bibliography_reference(
        ::Val{:authoryear_initials}, entry
    )
    return DocumenterCitations.format_authoryear_bibliography_reference(
        Val(:authoryear), _with_initials(entry)
    )
end

DocumenterCitations.format_citation(::Val{:authoryear_initials}, args...) =
    DocumenterCitations.format_citation(Val(:authoryear), args...)

DocumenterCitations.bib_sorting(::Val{:authoryear_initials}) =
    DocumenterCitations.bib_sorting(Val(:authoryear))

DocumenterCitations.bib_html_list_style(::Val{:authoryear_initials}) =
    DocumenterCitations.bib_html_list_style(Val(:authoryear))
