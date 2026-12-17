"""A linkml-store adapter for TypeDB 3.x, targeting schemas that ``gen-typedb`` generated."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator, Optional

from linkml_store.api import Database
from linkml_store.api.queries import Query, QueryResult
from linkml_store.api.stores.typedb.connection_string import ConnectionString, parse_connection_string
from linkml_store.api.stores.typedb.typedb_collection import TypeDBCollection

if TYPE_CHECKING:  # pragma: no cover
    from typedb.driver import Driver, Transaction

logger = logging.getLogger(__name__)

DEFAULT_HANDLE = "typedb://admin:password@http://localhost:1729/linkml"
DEFAULT_DATABASE = "linkml"


class TypeDBDatabase(Database):
    """An adapter for TypeDB 3.x databases."""

    _driver: Optional["Driver"] = None
    collection_class = TypeDBCollection

    #: the open :meth:`batch_write` transaction
    _active_tx: Optional["Transaction"] = None

    def __init__(self, handle: Optional[str] = None, **kwargs):
        super().__init__(handle=handle or DEFAULT_HANDLE, **kwargs)

    def _parse_handle(self) -> ConnectionString:
        """Parse the handle, a TypeDB connection string as Studio writes it."""
        return parse_connection_string(self.handle)

    @property
    def _db_name(self) -> str:
        return self._parse_handle().database or DEFAULT_DATABASE

    @property
    def driver(self) -> "Driver":
        """Return the TypeDB driver, connecting on first use."""
        if self._driver is None:
            try:
                from typedb.driver import Credentials, DriverOptions, DriverTlsConfig, TypeDB
            except ImportError as e:  # pragma: no cover
                raise ImportError(
                    "The TypeDB adapter requires the typedb-driver package. "
                    "Install it with: pip install 'linkml-store[typedb]'"
                ) from e
            parsed = self._parse_handle()
            tls = DriverTlsConfig.enabled_with_native_root_ca() if parsed.tls else DriverTlsConfig.disabled()
            logger.info("Connecting to TypeDB at %s as %s (tls=%s)", parsed.addresses, parsed.username, parsed.tls)
            self._driver = TypeDB.driver(
                parsed.driver_addresses, Credentials(parsed.username, parsed.password), DriverOptions(tls)
            )
        return self._driver

    def transaction(self, transaction_type=None):
        """Open a transaction (READ by default) on the configured database."""
        from typedb.driver import TransactionType

        if transaction_type is None:
            transaction_type = TransactionType.READ
        return self.driver.transaction(self._db_name, transaction_type)

    @contextmanager
    def batch_write(self) -> Iterator["Transaction"]:
        """Route every collection write and read through one transaction, committed on exit.

        TypeDB checks ``@card`` at commit, so cyclic data has to load in one transaction::

            with db.batch_write():
                for cls in order:
                    db.get_collection(cls).insert(objs[cls], mode=MODE_ENTITIES)
                for cls in order:
                    db.get_collection(cls).insert(objs[cls], mode=MODE_REFERENCES)
        """
        from typedb.driver import TransactionType

        if self._active_tx is not None:
            raise RuntimeError("A batch_write is already open on this database.")
        tx = self.driver.transaction(self._db_name, TransactionType.WRITE)
        self._active_tx = tx
        try:
            yield tx
        except BaseException:
            tx.close()
            raise
        else:
            tx.commit()
        finally:
            self._active_tx = None

    def commit(self, **kwargs):
        """No-op: each write commits its own transaction."""

    def close(self, **kwargs):
        """Close the driver connection, if one was opened."""
        if self._driver:
            self._driver.close()
            self._driver = None

    def drop(self, missing_ok=True, **kwargs):
        """Delete the TypeDB database named in the handle."""
        databases = self.driver.databases
        if databases.contains(self._db_name):
            databases.get(self._db_name).delete()
        elif not missing_ok:
            raise ValueError(f"No such TypeDB database: {self._db_name}")

    def query(self, query: Query, **kwargs) -> QueryResult:
        """Delegate a query to the collection named by ``from_table``."""
        if query.from_table:
            return self.get_collection(query.from_table).query(query, **kwargs)
        raise NotImplementedError(f"Querying without a table is not supported in {type(self).__name__}")

    def init_collections(self):
        """Create one collection per class in the LinkML schema."""
        if self._collections is None:
            self._collections = {}
        for class_name in self.schema_view.all_classes():
            if class_name not in self._collections:
                self._collections[class_name] = TypeDBCollection(name=class_name, parent=self)
